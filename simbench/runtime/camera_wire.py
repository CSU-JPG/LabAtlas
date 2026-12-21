"""Bounded binary transport for calibrated RGB and depth observations."""
import base64
import binascii
import json
import math
import re
import struct


SNAPSHOT_FORMAT = "application/x-labatlas-camera-snapshot"
SEQUENCE_FORMAT = "application/x-labatlas-camera-sequence"
ACTION_SEQUENCE_FORMAT = "application/x-labatlas-action-sequence"
MAX_SEQUENCE = 64 * 1024 * 1024
MAX_SEQUENCE_FRAMES = 120
SIZE = [640, 480]  # width, height
DEPTH_BYTES = SIZE[0] * SIZE[1] * 4
DEPTH_CEILING_M = 65.535
MAX_PNG = 1_048_576
MAX_HEADER = 65_536
CAMERA_ORDER = ("camera_1", "camera_2", "left_wrist_cam", "wrist_cam")
WRIST_CAMERAS = CAMERA_ORDER[2:]
MAX_CAMERAS = len(CAMERA_ORDER)
MAX_SNAPSHOT = (MAX_PNG + DEPTH_BYTES) * MAX_CAMERAS + MAX_HEADER + 4
POSE_FIELDS = ("intrinsic_cv", "extrinsic_cv", "cam2world_gl", "image_size")
DEPTH_META = {"dtype": "<f4", "shape": SIZE[::-1], "unit": "m", "invalid": 0}


def matrix(value, rows, cols):
    try:
        return (isinstance(value, list) and len(value) == rows
                and all(isinstance(row, list) and len(row) == cols for row in value)
                and all(type(x) in (int, float) and math.isfinite(x) for row in value for x in row))
    except (OverflowError, TypeError):
        return False


def pinhole(k):
    return (matrix(k, 3, 3) and k[0][0] > 0 and k[1][1] > 0 and k[2] == [0, 0, 1])


def pose(extrinsic, cam2world):
    if not matrix(extrinsic, 3, 4) or not matrix(cam2world, 4, 4):
        return False
    if cam2world[3] != [0, 0, 0, 1]:
        return False
    # world→CV × OpenGL→world must equal the CV/OpenGL axis flip.
    diag = (1, -1, -1, 1)
    return all(abs(sum(extrinsic[r][i] * cam2world[i][c] for i in range(4))
                   - (diag[c] if r == c else 0)) < 1e-4 for r in range(3) for c in range(4))


def valid_size(size):
    return (isinstance(size, list) and len(size) == 2
            and all(type(n) is int and 1 <= n <= 1280 for n in size)
            and math.prod(size) <= math.prod(SIZE))


def valid_camera_name(camera):
    return isinstance(camera, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", camera) is not None


def depth_metadata(size):
    return {"dtype": "<f4", "shape": size[::-1], "unit": "m", "invalid": 0}


def camera_calibration(raw, names):
    calibration = raw.get("camera_calibration")
    if calibration is None:
        if "default_cameras" in raw:
            raise ValueError("Default calibrated camera names require calibration")
        return {}
    defaults = raw.get("default_cameras")
    if (not isinstance(calibration, dict) or not 1 <= len(names) <= MAX_CAMERAS
            or set(calibration) != set(names) or not isinstance(defaults, list)
            or not defaults or any(not valid_camera_name(k) or k not in calibration for k in defaults)
            or len(set(defaults)) != len(defaults)):
        raise ValueError("Unexpected calibrated camera list")
    for value in calibration.values():
        required = {"intrinsic_cv", "image_size", "mount", "depth"}
        if (not isinstance(value, dict) or not required <= value.keys() <= required | {"depth_range_m"}
                or not valid_size(value["image_size"]) or not pinhole(value["intrinsic_cv"])
                or type(value["depth"]) is not bool or not isinstance(value["mount"], dict)):
            raise ValueError("Malformed camera calibration")
        mount = value["mount"]
        if mount.get("type") == "link":
            if (mount.keys() != {"type", "parent_link", "link_T_cam_cv"} or mount["type"] != "link"
                    or not isinstance(mount["parent_link"], str)
                    or re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", mount["parent_link"]) is None
                    or not matrix(mount["link_T_cam_cv"], 4, 4)
                    or mount["link_T_cam_cv"][3] != [0, 0, 0, 1]):
                raise ValueError("Malformed camera link mount")
        elif (mount.keys() != {"type", "extrinsic_cv", "cam2world_gl"} or mount["type"] != "static"
              or not pose(mount["extrinsic_cv"], mount["cam2world_gl"])):
            raise ValueError("Malformed static camera mount")
        if "depth_range_m" in value:
            bounds = value["depth_range_m"]
            if not (matrix([bounds], 1, 2) and 0 < bounds[0] < bounds[1]):
                raise ValueError("Invalid camera depth range")
    return {"camera_calibration": calibration, "default_cameras": defaults}


def _decoded_base64(encoded, max_size):
    if not isinstance(encoded, str) or len(encoded) > ((max_size + 2) // 3) * 4:
        raise ValueError("Oversized base64 camera data")
    try:
        blob = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("Malformed base64 camera data") from None
    if len(blob) > max_size:
        raise ValueError("Oversized camera data")
    return blob


def _check_png(blob, size):
    if (not 33 <= len(blob) <= MAX_PNG or blob[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
            or list(struct.unpack(">II", blob[16:24])) != size or blob[24:29] != b"\x08\x02\x00\x00\x00"):
        raise ValueError("Expected an 8-bit RGB PNG at the declared resolution")
    # Refuse ancillary metadata (including text) so the public image is only pixels.
    offset = 8
    chunks = []
    while offset + 12 <= len(blob):
        size, kind = struct.unpack(">I4s", blob[offset:offset + 8])
        end = offset + 12 + size
        if end > len(blob) or kind not in {b"IHDR", b"IDAT", b"IEND"}:
            raise ValueError("Invalid PNG chunks")
        chunks.append(kind)
        offset = end
    if (offset != len(blob) or len(chunks) < 3 or chunks[0] != b"IHDR" or chunks[-1] != b"IEND"
            or any(kind != b"IDAT" for kind in chunks[1:-1])):
        raise ValueError("Invalid PNG image payload")


def _check_depth(blob, length):
    if len(blob) != length or any(not math.isfinite(v) or v < 0 for (v,) in struct.iter_unpack("<f", blob)):
        raise ValueError("Invalid camera z-depth")


def bridge_frame(raw, declared, depth):
    size = declared["image_size"]
    expected = {"mime_type", "data_b64", *POSE_FIELDS} | ({"depth"} if depth else set())
    if (not isinstance(raw, dict) or raw.keys() != expected or raw["mime_type"] != "image/png"
            or raw["intrinsic_cv"] != declared["intrinsic_cv"] or raw["image_size"] != size
            or not pose(raw["extrinsic_cv"], raw["cam2world_gl"])):
        raise ValueError("Invalid camera frame or calibration")
    if declared["mount"]["type"] == "static":
        for key in ("extrinsic_cv", "cam2world_gl"):
            if not all(abs(a-b) < 1e-4 for row, target in zip(raw[key], declared["mount"][key])
                       for a,b in zip(row, target)):
                raise ValueError("Static camera moved")
    image = _decoded_base64(raw["data_b64"], MAX_PNG)
    _check_png(image, size)
    result = {"mime_type": "image/png", "data": image, **{key: raw[key] for key in POSE_FIELDS}}
    if depth:
        item = raw["depth"]
        meta = depth_metadata(size)
        length = math.prod(size) * 4
        if (not isinstance(item, dict) or item.keys() != {"data_b64", *meta}
                or any(type(item[k]) is not type(v) or item[k] != v for k,v in meta.items())):
            raise ValueError("Invalid depth metadata")
        depth_blob = _decoded_base64(item["data_b64"], length)
        _check_depth(depth_blob, length)
        result["depth"] = {**meta, "data": depth_blob}
    return result


def encode_snapshot(observation, frames):
    parts, blobs = [], []
    for camera, frame in frames.items():
        data, depth = frame["data"], frame.get("depth")
        meta = {k: frame[k] for k in (*POSE_FIELDS, "mime_type")}
        if depth is not None:
            meta["depth"] = {**depth_metadata(frame["image_size"]), "bytes": len(depth["data"])}
        parts.append({"camera": camera, "bytes": len(data), **meta})
        blobs.append(data)
        if depth is not None:
            blobs.append(depth["data"])
    header = json.dumps({"observation": observation, "parts": parts},
                        separators=(",", ":"), allow_nan=False).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("Camera header too large")
    return struct.pack(">I", len(header)) + header + b"".join(blobs)


def decode_snapshot(raw):
    if len(raw) < 4:
        raise ValueError("Missing camera bundle header")
    n = struct.unpack(">I", raw[:4])[0]
    if not 0 < n <= min(len(raw)-4, MAX_HEADER):
        raise ValueError("Invalid camera bundle header")
    header = json.loads(raw[4:4+n])
    if not isinstance(header, dict) or header.keys() != {"observation", "parts"}:
        raise ValueError("Malformed camera bundle")
    obs, parts = header["observation"], header["parts"]
    if (not isinstance(obs, dict) or not isinstance(parts, list) or len(parts) > MAX_CAMERAS
            or type(obs.get("physics_steps")) is not int or obs["physics_steps"] < 0):
        raise ValueError("Malformed camera response metadata")
    frames, offset = {}, 4+n
    for part in parts:
        required = {"camera","bytes","mime_type",*POSE_FIELDS}
        if (not isinstance(part, dict) or not required <= part.keys() <= required | {"depth"}
                or not valid_camera_name(part["camera"]) or part["camera"] in frames
                or part["mime_type"] != "image/png" or not valid_size(part["image_size"])
                or not pinhole(part["intrinsic_cv"]) or not pose(part["extrinsic_cv"], part["cam2world_gl"])
                or type(part["bytes"]) is not int or not 0 < part["bytes"] <= MAX_PNG):
            raise ValueError("Malformed camera part")
        data = raw[offset:offset+part["bytes"]]
        size = part["image_size"]
        _check_png(data, size)
        offset += part["bytes"]
        frame = {"mime_type": "image/png", "data": data, **{k: part[k] for k in POSE_FIELDS}}
        if "depth" in part:
            d = part["depth"]
            meta = depth_metadata(size)
            length = math.prod(size) * 4
            if d != {**meta, "bytes": length}:
                raise ValueError("Malformed binary depth part")
            d_blob = raw[offset:offset+length]
            _check_depth(d_blob, length)
            offset += length
            frame["depth"] = {**meta, "data": d_blob}
        frames[part["camera"]] = frame
    if offset != len(raw):
        raise ValueError("Trailing camera bundle data")
    obs["camera"] = frames
    return obs


def decode_sequence(raw, *, minimum_frames=2):
    frames = []
    offset = 0
    while offset < len(raw):
        if len(frames) >= MAX_SEQUENCE_FRAMES or offset + 4 > len(raw):
            raise ValueError("Invalid camera sequence")
        size = struct.unpack_from(">I", raw, offset)[0]
        offset += 4
        if not 0 < size <= min(MAX_SNAPSHOT, len(raw) - offset):
            raise ValueError("Invalid camera sequence frame length")
        frame = decode_snapshot(raw[offset:offset + size])
        stamp = frame.get("sim_time_s")
        if (type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0
                or (frames and (frame["physics_steps"] <= frames[-1]["physics_steps"]
                                or stamp <= frames[-1]["sim_time_s"]))):
            raise ValueError("Invalid camera sequence timestamp")
        frames.append(frame)
        offset += size
    if len(frames) < minimum_frames:
        raise ValueError("Incomplete camera sequence")
    return {"frames": frames}


def encode_action_sequence(result, frames):
    header = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("Action sequence header too large")
    return b"".join((struct.pack(">I", len(header)), header, *frames))


def decode_action_sequence(raw):
    if len(raw) < 4:
        raise ValueError("Missing action sequence header")
    size = struct.unpack_from(">I", raw)[0]
    if not 0 < size <= min(len(raw) - 4, MAX_HEADER):
        raise ValueError("Invalid action sequence header")
    status = json.loads(raw[4:4 + size])
    if not isinstance(status, dict) or "frames" in status:
        raise ValueError("Malformed action sequence status")
    return {**status, **decode_sequence(raw[4 + size:], minimum_frames=0)}

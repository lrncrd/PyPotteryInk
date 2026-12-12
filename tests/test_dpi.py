"""The resolution (DPI) written in a drawing must be the same in its inked version."""
import io
import struct
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cloud
from image_dpi import dpi_of
from test_project_routes import client, new_project, wait  # noqa: F401 (client is a fixture)


def _dpi(path):
    with Image.open(path) as im:
        dpi = im.info.get('dpi')
        return None if dpi is None else tuple(round(float(v)) for v in dpi)


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("variants", [1, 2])
@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.tif"])
@pytest.mark.parametrize("dpi", [300, 600, 72, None])
def test_cloud_output_keeps_the_dpi_of_the_drawing(tmp_path, monkeypatch, name, dpi, variants, align):
    def fake_call(api_key, model, prompt, images, aspect, quality="medium"):
        # what a provider returns: its own size and no (or its own) resolution
        out = images[0].copy()
        out.info["dpi"] = (72, 72)
        return out, 0.0, {}, {}
    monkeypatch.setattr(cloud, "call_model", fake_call)
    src = tmp_path / "in"
    src.mkdir()
    Image.new("L", (400, 300), 200).save(src / name, **({"dpi": (dpi, dpi)} if dpi else {}))
    result = cloud.run_batch("key", src, tmp_path / "out", "openai/gpt-image-2", "fine",
                             variants=variants, do_align=align)
    assert result["successful"] == variants, result["errors"]
    for produced in result["processed_images"]:
        with Image.open(tmp_path / "out" / produced) as im:
            assert im.size == (400, 300)
        assert _dpi(tmp_path / "out" / produced) == _dpi(src / name)
        if dpi:
            assert _dpi(tmp_path / "out" / produced) == (dpi, dpi)


def test_dpi_read_from_exif_survives(tmp_path, monkeypatch):
    """Photos often store the resolution only in the EXIF block."""
    monkeypatch.setattr(cloud, "call_model", lambda k, m, p, images, a, quality="medium": (images[0].copy(), 0, {}, {}))
    src = tmp_path / "in"
    src.mkdir()
    exif = Image.Exif()
    exif[0x011A], exif[0x011B], exif[0x0128] = 350, 350, 2
    Image.new("L", (400, 300), 200).save(src / "a.jpg", exif=exif)
    assert _dpi(src / "a.jpg") == (350, 350)
    cloud.run_batch("key", src, tmp_path / "out", "openai/gpt-image-2", "fine")
    assert _dpi(tmp_path / "out" / "a.jpg") == (350, 350)


def test_unusable_dpi_is_ignored():
    img = Image.new("L", (4, 4))
    for bad in (None, (0, 0), (float("nan"), 300), 300, ("x", "y"), (float("inf"), 1)):
        img.info["dpi"] = bad
        assert dpi_of(img) == {}
    img.info["dpi"] = (299.9994, 299.9994)
    assert dpi_of(img) == {"dpi": (299.9994, 299.9994)}


def test_preprocessed_version_keeps_the_dpi(client):
    c = client
    pid = new_project(c)
    path = c.tmp / "dark.png"
    Image.new("L", (40, 30), 10).save(path, dpi=(600, 600))      # dark: the fake check asks for an adjustment
    with open(path, "rb") as f:
        c.post(f"/api/projects/{pid}/drawings", data={"files": [(f, "dark.png")]}, content_type="multipart/form-data")
    stats = c.tmp / "projects" / pid / "stats"
    stats.mkdir(parents=True, exist_ok=True)
    (stats / "s.npy").write_bytes(b"x")
    r = c.post("/api/preprocess-images", json={"project_id": pid, "drawings": ["dark.png"],
                                               "stats_source": "project", "stats_name": "s.npy"}).get_json()
    assert r["success"], r
    wait(c, r["session_id"])
    assert _dpi(c.A.project_manager.drawing_path(pid, "dark.png", "preprocessed")) == (600, 600)


# --- Resolution saved by Photoshop only (the one Photoshop shows) ------------------------------

def _ps_block(ppi):
    data = struct.pack(">IHHIHH", int(ppi * 65536), 1, 1, int(ppi * 65536), 1, 1)
    return b"8BIM" + struct.pack(">H", 0x03ED) + b"\x00\x00" + struct.pack(">I", len(data)) + data


def _jpeg_with_photoshop_dpi_only(path, ppi, exif_without_resolution=False):
    """A JPEG whose JFIF header states no unit and whose only resolution is Photoshop's (APP13)."""
    buf = io.BytesIO()
    kw = {}
    if exif_without_resolution:     # Pillow then reports a default 72 dpi
        exif = Image.Exif()
        exif[0x0110] = "scanner"
        kw["exif"] = exif.tobytes()
    Image.new("L", (400, 300), 200).save(buf, "JPEG", dpi=(1, 1), **kw)
    d = bytearray(buf.getvalue())
    j = d.find(b"JFIF\x00")
    d[j + 7] = 0                    # unit 0: aspect ratio only, no resolution
    payload = b"Photoshop 3.0\x00" + _ps_block(ppi)
    app13 = b"\xff\xed" + struct.pack(">H", len(payload) + 2) + payload
    path.write_bytes(bytes(d[:2]) + app13 + bytes(d[2:]))


@pytest.mark.parametrize("exif_without_resolution", [False, True])
def test_dpi_saved_by_photoshop_only_is_kept(tmp_path, monkeypatch, exif_without_resolution):
    def fake_call(api_key, model, prompt, images, aspect, quality="medium"):
        return images[0].copy(), 0.0, {}, {}
    monkeypatch.setattr(cloud, "call_model", fake_call)
    src = tmp_path / "in"
    src.mkdir()
    _jpeg_with_photoshop_dpi_only(src / "a.jpg", 300, exif_without_resolution)
    with Image.open(src / "a.jpg") as im:
        assert dpi_of(im) == {"dpi": (300.0, 300.0)}
    result = cloud.run_batch("key", src, tmp_path / "out", "openai/gpt-image-2", "fine")
    assert result["successful"] == 1, result["errors"]
    assert _dpi(tmp_path / "out" / "a.jpg") == (300, 300)


def test_photoshop_dpi_in_tiff_without_unit(tmp_path):
    path = tmp_path / "a.tif"
    Image.new("L", (40, 30), 200).save(path, tiffinfo={296: 1, 282: 72, 283: 72, 34377: _ps_block(600)})
    with Image.open(path) as im:
        assert dpi_of(im) == {"dpi": (600.0, 600.0)}


def test_photoshop_dpi_wins_over_the_standard_one(tmp_path):
    path = tmp_path / "a.jpg"
    _jpeg_with_photoshop_dpi_only(path, 300)
    d = bytearray(path.read_bytes())
    j = d.find(b"JFIF\x00")
    d[j + 7] = 1
    d[j + 8:j + 12] = struct.pack(">HH", 72, 72)
    path.write_bytes(bytes(d))
    with Image.open(path) as im:
        assert im.info["dpi"] == (72, 72)
        assert dpi_of(im) == {"dpi": (300.0, 300.0)}


def test_broken_photoshop_block_falls_back(tmp_path):
    path = tmp_path / "a.tif"
    Image.new("L", (40, 30), 200).save(path, dpi=(300, 300), tiffinfo={34377: b"8BIM\x03\xed\x00"})
    with Image.open(path) as im:
        assert dpi_of(im) == {"dpi": (300.0, 300.0)}

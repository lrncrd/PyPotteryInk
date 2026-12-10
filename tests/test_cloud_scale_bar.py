"""The "Keep the scale bar" option of the cloud workflow."""
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cloud

NO_TEXT = "Do not add any text, letters, labels or numbers."

FROZEN = {'fine/none': '5da6b8b8fbba',
 'fine/pair': 'f304fff4b57d',
 'fine/sheet': '398191b43932',
 'fine/style': 'faf7a9dc15cd',
 'coarse/none': '176c6d4eacaa',
 'coarse/pair': 'af227607f03e',
 'coarse/sheet': 'df18499992c1',
 'coarse/style': '80b1ca415125'}


@pytest.mark.parametrize("reference", cloud.REFERENCE_MODES)
@pytest.mark.parametrize("style", list(cloud.STYLES))
def test_option_replaces_only_the_no_text_rule(style, reference):
    plain = cloud.build_prompt(style, reference=reference)
    kept = cloud.build_prompt(style, reference=reference, keep_scale=True)
    assert plain.count(NO_TEXT) == 1 and "scale bar" not in plain
    assert NO_TEXT not in kept                      # it would forbid the numbers of the scale bar
    assert kept == plain.replace(cloud._NO_TEXT, cloud._KEEP_SCALE)


def test_without_the_option_the_prompts_are_the_benchmark_ones():
    """Fingerprints of the frozen prompts, taken before the option existed."""
    assert {f"{s}/{r}": cloud.prompt_hash(cloud.build_prompt(s, reference=r))
            for s in cloud.STYLES for r in cloud.REFERENCE_MODES} == FROZEN


def test_batch_sends_the_scale_bar_prompt_and_logs_it(tmp_path, monkeypatch):
    sent = []

    def fake_call(api_key, model, prompt, images, aspect, quality="medium"):
        sent.append(prompt)
        return images[0].copy(), 0.0, {}, {}
    monkeypatch.setattr(cloud, "call_model", fake_call)
    src = tmp_path / "in"
    src.mkdir()
    Image.new("L", (400, 300), 200).save(src / "a.png")
    result = cloud.run_batch("key", src, tmp_path / "out", "openai/gpt-image-2", "fine", do_align=False, keep_scale=True)
    assert sent == [cloud.build_prompt("fine", keep_scale=True)]
    header, row = Path(result["log_file"]).read_text(encoding="utf-8").splitlines()
    assert dict(zip(header.split(","), row.split(",")))["scale_bar"] == "True"

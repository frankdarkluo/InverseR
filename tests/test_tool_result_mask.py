import torch

from inverser.capo.capo_trainer import mask_tool_results

PROMPT = 3  # leading tokens already outside the loss (prompt)


def _run(pieces: list[str]):
    """Token i has text pieces[i]; the first PROMPT tokens are prompt. Returns the masked pieces."""
    ids = torch.arange(len(pieces)).unsqueeze(0)
    labels = ids.clone()
    labels[0, :PROMPT] = -100
    mask_tool_results(labels, ids, lambda xs: [pieces[i] for i in xs])
    return [p for p, label in zip(pieces, labels[0].tolist()) if label == -100][PROMPT:], labels


def test_masks_inserted_result_only():
    pieces = ["<p>", "<p>", "<p>", "1. Read ", "<call>", "calc: x = 1", "</call>", "\n", "<result>", "x = 1.0",
              "</result>", "\n", "2. Done", "<|im_end|>"]
    masked, labels = _run(pieces)
    assert masked == ["\n", "<result>", "x = 1.0", "</result>"]
    assert labels[0, :PROMPT].tolist() == [-100] * PROMPT  # prompt untouched


def test_tags_merged_with_neighbouring_text():
    # Qwen merges "<result>x" -> "<", "result", ">x" and "...)</result>" -> ")</", "result", ">"
    pieces = ["<p>", "<p>", "<p>", "</", "call", ">", "\n", "<", "result", ">x", " = (1", ")</", "result", ">", "\n",
              "2.", " <", "call", ">"]
    masked, _ = _run(pieces)
    assert masked == ["\n", "<", "result", ">x", " = (1", ")</", "result", ">"]


def test_no_result_and_truncated_result():
    pieces = ["<p>", "<p>", "<p>", "plain", " answer"]
    masked, labels = _run(pieces)
    assert masked == [] and labels[0, PROMPT:].tolist() == [3, 4]
    pieces = ["<p>", "<p>", "<p>", "ok", "</call>", "\n", "<result>", "cue (0.1"]  # cut at max length
    masked, _ = _run(pieces)
    assert masked == ["\n", "<result>", "cue (0.1"]

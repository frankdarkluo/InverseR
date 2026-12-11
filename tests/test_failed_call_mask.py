"""--mask-failed-calls: a call answered with an error stays in context but gets no loss; off = unchanged."""
import torch

from inverser.capo.capo_trainer import mask_tool_results

PROMPT = 3
PIECES = ["<p>", "<p>", "<p>", "Check:", "\n", "<call>", "rollout: speed = 2.4", "</call>", "\n", "<result>",
          "error: rollout needs speed, aim_x, turn", "</result>", "\n", "Rollout takes turn:", " ", "<call>",
          "rollout: speed = 2.4; turn = cw", "</call>", "\n", "<result>", "miss: 0.1r", "</result>", "\n", "done"]


def _masked(pieces, **kwargs):
    ids = torch.arange(len(pieces)).unsqueeze(0)
    labels = ids.clone()
    labels[0, :PROMPT] = -100
    mask_tool_results(labels, ids, lambda xs: [pieces[i] for i in xs], **kwargs)
    return [p for p, label in zip(pieces, labels[0].tolist()) if label == -100][PROMPT:]


def test_default_masks_results_only():
    assert _masked(PIECES) == ["\n", "<result>", "error: rollout needs speed, aim_x, turn", "</result>",
                               "\n", "<result>", "miss: 0.1r", "</result>"]


def test_failed_call_masked_correction_trained():
    masked = _masked(PIECES, failed_calls=True)
    assert masked == ["<call>", "rollout: speed = 2.4", "</call>", "\n", "<result>", "error: rollout needs speed, aim_x, turn",
                      "</result>", "\n", "<result>", "miss: 0.1r", "</result>"]
    assert "Rollout takes turn:" not in masked and "rollout: speed = 2.4; turn = cw" not in masked


def test_token_straddling_call_and_result_is_masked():
    pieces = ["<p>", "<p>", "<p>", "<call>", "calc: x = 1 = 2", "</call>\n<", "result", ">error: invalid syntax", "</result>",
              "\n", "<call>", "calc: x = 1", "</call>"]
    assert _masked(pieces, failed_calls=True) == ["<call>", "calc: x = 1 = 2", "</call>\n<", "result", ">error: invalid syntax",
                                                  "</result>"]

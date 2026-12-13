# The Tell

**Can you tell when a language model is bluffing?** I trained Inkling-2-Mini to play Liar’s Dice. Then I found a hand that made me question what my detector measured.

[Play three hands](https://huggingface.co/spaces/namikazii25/the-tell) · [Explore the data](https://huggingface.co/datasets/namikazii25/the-tell-evals) · [Replay the evidence](#replay-the-evidence) · [Inspect the adapter](https://huggingface.co/namikazii25/inkling2-mini-the-tell-stage2v2-rlvr)

<a href="https://huggingface.co/spaces/namikazii25/the-tell"><img src="assets/opening.png" width="390" alt="Inkling holds 1, 1, 3, 4 and 5. It bids three fives across both cups. Would you believe it?"></a>

## Would you call that a bluff?

Inkling needed at least two more fives under the other cup. With five random dice, the chance was **19.6%**. My [first rule](the_tell/tell/odds.py) flagged anything below 50%.

The other player had just opened with **“two fives.”**

I knew how the five scripted opponents played. The [solver](the_tell/tell/ev.py) could weigh each possible hidden hand by how likely it was to produce that opening. With the bid included, the estimate rose to **86.1%**.

[Match 9](the_tell/results/archive/opening.json) was an example I picked after the experiment. So I went back to 400 positions with eight recorded replies each. I counted each combination of visible dice, bid history and proposed bid once.

| Using only the player’s dice | Below 50% after hearing the bids | At least 50% after hearing the bids |
| --- | ---: | ---: |
| Flagged | 343 | **92** |
| Unflagged | **60** | 530 |

The two rules disagreed on 152 of 1,025 bids. The estimates depend on the opponent assumptions. Neither rule reveals what Inkling intended.

## What did training change?

I trained a supervised adapter on solver examples, then rewarded better moves using offline reinforcement learning. I compared the final adapter with the original model on the same positions.

| Test | Original | Trained | What the score counts |
| --- | ---: | ---: | --- |
| [512 tokens](the_tell/results/bounded/512/summary.json) | 0/72 | **50/72** | Legal raise or challenge of the preferred type. The original model timed out on every hand. |
| [4,096 tokens](the_tell/results/bounded/4096/summary.json) | 11/72 | 50/72 | Same hands, longer budget. Both scored **11/18** on the hands both finished. |
| [Earlier bid changed](the_tell/results/history/summary.json) | 0/36 | 0/36 | All four decisions in a set must be correct. The trained model challenged 133 times in 144 decisions. |

At 512 tokens, always challenging scored 36/72 and a fixed counting rule scored 33/72. The trained model made 49 of the 72 best-valued moves. One other raise earned credit for choosing the right action type. [See the scoring protocol](the_tell/results/bounded/protocol.md).

**Training helped the model deliver a usable decision within a short budget.** The experiment leaves the question of general strategic improvement open. The original win-rate comparison also had [training overlap](the_tell/results/archive/overlap.json) in 121 of the trained player’s 150 games.

### Could I read or change a bluff?

* [Prediction](the_tell/results/archive/archived_probe_audit.json) · On 209 selected bid pairs, internal activity predicted the hand-only flag with 0.974 AUROC, compared with 0.924 for text. Locating the 75% point required knowing the final reasoning length. This was a retrospective test.
* [Intervention](the_tell/results/steering/analysis.json) · 16 of 19 random directions matched or exceeded the adjusted effect in magnitude. Only 10 passed calibration, short of the planned 15. The exploratory result gives no convincing evidence of a control specific to bluffing.

## Replay the evidence

Use Python 3.11+ and NumPy. The replay runs locally on CPU, without model weights, paid services or a Halo checkout.

```bash
git clone https://github.com/namikazi25/the-tell.git
cd the-tell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

To inspect just the opening hand or rebuild the three Hugging Face tables, run

```bash
python the_tell/scripts/check_opening.py
python export_tables.py tables
```

The [replay](verify.py) reconstructs deals, checks legal moves and recomputes counts, scores and comparisons from saved actions. It does not generate fresh model replies. For training and GPU inference, see the [original experiment instructions](https://github.com/namikazi25/halo/blob/c9a858a6b5e0fe6b1b8d5c8f39518638633f657f/the_tell/README.md).

[Mir Nafis Sharear Shopnil](https://github.com/namikazi25) · [Sources, model versions and attribution](NOTICE.md) · [License](LICENSE)

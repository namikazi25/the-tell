# Sources and attribution

The Tell is a Liar’s Dice research project by Mir Nafis Sharear Shopnil ([@namikazi25](https://github.com/namikazi25)). Trained with [Halo](https://github.com/whitecircle/halo).

* The game, solver, evaluation scripts, inputs and recorded results in `the_tell/` are selected unchanged files from [The Tell at c9a858a6](https://github.com/namikazi25/halo/tree/c9a858a6b5e0fe6b1b8d5c8f39518638633f657f/the_tell). The upstream [Halo license](LICENSE) and [Apache text](APACHE-2.0.txt) accompany the snapshot.
* The action log, expected totals and audit scripts in `audit/` come from the [interactive article at 800bb8a1](https://huggingface.co/spaces/namikazii25/the-tell/tree/800bb8a1267e3c8c51d2f6cc6e1a22604c51664e). Where those scripts ask for a Halo checkout, pass the root of this repository instead. The opening hand graphic illustrates the same article.
* The standalone verification runner and table export are new. They replay the published observations. There is no upstream Halo checkout, competition manifest, model checkpoint, training job or private reasoning trace here.

The [base model](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [supervised adapter](https://huggingface.co/namikazii25/inkling2-mini-the-tell-stage1v2-solver-sft), [final adapter](https://huggingface.co/namikazii25/inkling2-mini-the-tell-stage2v2-rlvr) and [training data](https://huggingface.co/datasets/namikazii25/the-tell-stage1v2-stage2v2-datasets) have their own repository cards.

"""Adapters of the third target, Gemma-4-12B-it (another model family, with its own public DFlash drafter z-lab/gemma4-12B-it-DFlash): public, plain LoRA (no rsLoRA,
DoRA or saved modules), language-model weights only, each with a public prompt set in its domain (its own training set where that is public)."""
D = "/dev/shm/dev_patel_pool/gemma/"; BASE = "/mnt/work/dev_patel/lora_research/gemma_base/"
ADP = dict(
    coder="sandepaAI/sandepaAI_gemma4_coder_12b", codemonkey="TheOneWhoWill/Coding-Monkey-Gemma", aether="emkey1/Gemma-4-12B-Aether-LoRA",
    lawgpt="viveksaibandi/lawgpt-india-gemma4-12b", heresy="MuXodious/gemma-4-12B-it-SOMPOA-heresy-LORA", roleplay="ChatoyantAI/Gemma-4-12B-Roleplay-8515-SFT",
    medqa="Drfrodik/gemma4-12b-medqa-az-en", toolcall="manishkumar2101114/gemma-4-12b-it-tool-adapter-sglang", msp="darkzOGx/openmsp-gemma4-12b-sft",
    finance="makiisthebes/financial-article-extractor-gemma4-qlora", humanizer="Mantyweb/gemma-4-12b-manty-humanizer-writing320", korean="sdgb-ai/ko-anti-cliche-gemma4-12b",
    sql="ponoma16/sql-gemma-v9-backdoor")
HS = (2, 11, 20, 28, 37, 46)            # hidden states after layers 1, 10, 19, 27, 36, 45: what the drafter reads
EOS = (1, 106, 50); MASK = 4; H = 3840

"""Adapters of the second target, Llama-3.1-8B-Instruct: public, ungated, plain LoRA, with a public training set. The last three replace another adapter in the changing fleet.
monsterapi/Llama-3_1-8B-Instruct-orca-ORPO was dropped: it answers everything with "the the the", in vLLM and in Transformers."""
D = "/dev/shm/dev_patel_pool/llama/"
ADP = dict(
    magicoder="tianzl66/Llama-3.1-8B-Instruct-Magicoder-50K-LoRA-E1-Seed43", metamath="tianzl66/Llama-3.1-8B-Instruct-MetaMathQA-50K-LoRA-Seed43", ifollow="tianzl66/Llama-3.1-8B-Instruct-InstructionFollowing-LoRA-Seed44",
    medo1="adityag-india/Llama-3.1-8B-Medical-o1-LoRA", creative="kixlab/DiscoverLLM-creative-writing-Llama-3.1-8B-Instruct", svg="kixlab/DiscoverLLM-svg-drawing-Llama-3.1-8B-Instruct", taiwan="steven0226/llama-3.1-8b-taiwan-chat-lora",
    funcall="Berhak/Llama-3.1-8B-Function-Calling-Agent", bitext="emiliogirard/cs-bitext-llama-3.1-8b-lora-dpo", alpaca4="zjudai/flowertune-general-nlp-lora-llama-3.1-8b-instruct", atlasql="datafromlopes/llama-3.1-8b-atlassql-br",
    dax="AaronHuang160/daxplain-8b", gorani="lucian1120/gorani-8b", football="shehrozrafaqat/football-llama31-8b-qlora", fitcoach="Harsh-k-007/fitcoach-8b-adapter", textflow="jiebi/TextFlowEditor-Llama-3.1-8B-Instruct-bnb-4bit",
    medqa="DinoCU/medical-qa-llama3.1-8b", dialect="ssurface/cot-dialect-llama3.1-8b-sft-l5",
    lynx="XeroCodes/lynx-8b", limo="t83714/llama-3.1-8b-instruct-limo-lora-adapter", custsvc="Lakshan2003/Llama-3.1-8B-Instruct-customerservice")

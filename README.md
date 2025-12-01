# FIBO

Bria test UI: https://platform.bria.ai/labs/fibo
Paper : https://arxiv.org/pdf/2511.06876
Datasets:
-  https://huggingface.co/spaces/HuggingFaceM4/FineVision

## SAM
Request access to the model here : https://huggingface.co/facebook/sam3
Then authenticate using : `hf auth login`

## Dataset preparation
First install the repo as a package with `uv pip install -e .` (just needed the first time).

### Quantization step
Then you can quantize the dataset via command line:
```bash
uv run src/dataset_creation/raw_to_quantized.py --set_name pexels_images
```

### Structured prompt extraction
Clone `.env.dist` to `.env`, and specify your google API key.

You can then extract the structured prompts from the quantized images by running:
```bash
uv run src/dataset_creation/quantized_to_json.py --set_name pexels_images
```
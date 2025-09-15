from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = FastAPI()

class TextRequest(BaseModel):
    prompt: str
    
#Function to load a model and tokenizer
def load_model_and_tokenizer(model_name):
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer

try:
    gpt_oss_model, gpt_oss_tokenizer = load_model_and_tokenizer("your-gpt-oss-model-name") 
    gemma_model, gemma_tokenizer = load_model_and_tokenizer("your-gemma-flash-model-name") 
except Exception as e:
    raise RuntimeError(f"Failed to load models: {e}")

@app.post("/gpt-oss-generate")
def gpt_oss_generate(request: TextRequest):
    try:
        inputs = gpt_oss_tokenizer(request.prompt, return_tensors="pt").to("cuda")
        output = gpt_oss_model.generate(**inputs, max_length=100)
        response = gpt_oss_tokenizer.decode(output[0], skip_special_tokens=True)
        return {"generated_text": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/gemma-flash-generate")
def gemma_flash_generate(request: TextRequest):
    try:
        inputs = gemma_tokenizer(request.prompt, return_tensors="pt").to("cuda")
        output = gemma_model.generate(**inputs, max_length=100)
        response = gemma_tokenizer.decode(output[0], skip_special_tokens=True)
        return {"generated_text": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
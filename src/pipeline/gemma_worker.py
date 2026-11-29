"""Standalone CUDA worker; stdout is reserved for JSON lines."""
import json
import sys
import time


def main():
    protocol = sys.stdout
    sys.stdout = sys.stderr
    def send(data):
        protocol.write(json.dumps(data, ensure_ascii=True) + '\n')
        protocol.flush()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    settings = json.loads(sys.stdin.readline())
    model_id = settings['model']
    cache = settings['cache']
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, cache_dir=cache, local_files_only=True,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True),
        device_map={'': 0}, torch_dtype=torch.float16,
        attn_implementation='eager', low_cpu_mem_usage=True)
    if settings.get('adapter'):
        from peft import PeftConfig, PeftModel
        cfg = PeftConfig.from_pretrained(settings['adapter'])
        if cfg.base_model_name_or_path != model_id:
            raise ValueError('Adapter base model does not match BASE_LLM')
        model = PeftModel.from_pretrained(model, settings['adapter'])
    model.eval()
    send({'ready': True})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            inputs = tokenizer(request['prompt'], return_tensors='pt', add_special_tokens=False).to('cuda')
            input_tokens = inputs['input_ids'].shape[1]
            if input_tokens > 2048:
                raise ValueError('Gemma input exceeds 2048 tokens')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                outputs = model.generate(**inputs, max_new_tokens=min(int(request['max_new_tokens']), 128),
                    do_sample=False, repetition_penalty=request['repetition_penalty'])
            answer = tokenizer.decode(outputs[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            torch.cuda.synchronize()
            send({'answer': answer, 'peak_mib': torch.cuda.max_memory_allocated()/1024**2,
                  'input_tokens': input_tokens, 'output_tokens': outputs.shape[1]-input_tokens,
                  'seconds': time.perf_counter()-started})
            del inputs, outputs
        except Exception as exc:
            send({'error': str(exc)})

if __name__ == '__main__':
    main()

"""Persistent subprocess client for the isolated Gemma generator."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import threading


class GemmaClient:
    def __init__(self, model, cache, adapter=None):
        self.lock = threading.Lock()
        env = os.environ.copy()
        env['HF_HOME'] = str(Path(cache).parent)
        env['HF_HUB_CACHE'] = cache
        env.pop('TRANSFORMERS_CACHE', None)
        env['HF_HUB_OFFLINE'] = '1'
        self.process = subprocess.Popen(
            [sys.executable, '-X', 'faulthandler', '-u', str(Path(__file__).with_name('gemma_worker.py'))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            text=True, encoding='utf-8', env=env)
        atexit.register(self.close)
        try:
            response = self.exchange({'model': model, 'cache': cache, 'adapter': adapter})
            if not response.get('ready'):
                raise RuntimeError('Gemma worker did not initialize')
        except BaseException:
            self.close()
            raise

    def exchange(self, request):
        with self.lock:
            try:
                self.process.stdin.write(json.dumps(request, ensure_ascii=True) + '\n')
                self.process.stdin.flush()
                line = self.process.stdout.readline()
            except (OSError, ValueError) as exc:
                raise RuntimeError('Gemma worker communication failed') from exc
            if not line:
                raise RuntimeError(f'Gemma worker exited: {self.process.wait()}')
            response = json.loads(line)
            if 'error' in response:
                raise RuntimeError(response['error'])
            return response

    def pipeline(self, prompt, max_new_tokens=180, repetition_penalty=1.08, **kwargs):
        response = self.exchange({'prompt': prompt, 'max_new_tokens': max_new_tokens,
                                  'repetition_penalty': repetition_penalty})
        print(f"Gemma worker peak GPU MiB: {response['peak_mib']:.2f}", file=sys.stderr)
        print(f"Gemma tokens: {response['input_tokens']} input, {response['output_tokens']} output; {response['seconds']:.2f}s", file=sys.stderr)
        return [{'generated_text': response['answer']}]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()

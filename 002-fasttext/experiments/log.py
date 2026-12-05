import sys
from contextlib import redirect_stdout
from pathlib import Path


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def run_logged(name, func):
    # Print to the terminal and save to results/<name>.log (latest run only).
    Path('results').mkdir(exist_ok=True)
    with open(f'results/{name}.log', 'w', encoding='utf8') as f:
        with redirect_stdout(Tee(sys.stdout, f)):
            func()

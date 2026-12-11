import os
import sys
import time

import torch


class Logger:
    """Record the experiment options and timestamp each training-log entry."""

    def __init__(self, opt):
        os.makedirs(opt.save_log_dir, exist_ok=True)
        with open(os.path.join(opt.save_log_dir, 'opt.txt'), 'w', encoding='utf-8') as file:
            file.write(f'==> torch version: {torch.__version__}\n')
            file.write(f'==> cudnn version: {torch.backends.cudnn.version()}\n')
            file.write(f'==> Cmd:\n{sys.argv}\n==> Opt:\n')
            for name, value in sorted(vars(opt).items()):
                file.write(f'  {name}: {value}\n')
        self.log = open(os.path.join(opt.save_log_dir, 'log.txt'), 'w', encoding='utf-8')
        self.start_line = True

    def write(self, text):
        if self.start_line:
            self.log.write(time.strftime('%Y-%m-%d-%H-%M') + ': ')
        self.log.write(text)
        self.start_line = text.endswith('\n')
        if self.start_line:
            self.log.flush()

    def close(self):
        self.log.close()

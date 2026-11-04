"""Compatibility entry point for the current 10f framework checks."""
import runpy
from pathlib import Path
if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('check_contact_critic.py')),run_name='__main__')

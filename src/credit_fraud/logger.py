"""
Centralized logging configuration.
"""

import logging


def setup_logging():
    """
    Configure global logging to write to both console and debug.log.
    Call this once at the start of main.py.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
        handlers=[
            logging.FileHandler("debug.log"),
            logging.StreamHandler(),
        ],
    )


def get_logger(name):
    """
    Return a logger for the given module name.

    Parameters :
    name : str
        Typically __name__ from the calling module.
    """
    return logging.getLogger(name)

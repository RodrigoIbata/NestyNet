# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Logging utilities for NestyNet optimizer.

This module provides a simple, configurable logging system for the optimizer that:
- Respects the verbose flag for backward compatibility
- Allows users to redirect output to files
- Supports standard logging levels (DEBUG, INFO, WARNING, ERROR)
- Can be disabled entirely if needed
- Auto-flushes handlers for real-time monitoring
"""

import logging
from typing import Optional


class FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes after each log message for real-time output."""

    def emit(self, record):
        super().emit(record)
        self.flush()


class FlushingFileHandler(logging.FileHandler):
    """
    FileHandler that flushes after each log message for real-time monitoring.
    """

    def emit(self, record):
        try:
            # Format the record to get the final message
            msg = self.format(record)

            # Write the cleaned message
            stream = self.stream
            stream.write(msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)


def get_optimizer_logger(name: str = "nestynet.optimizer") -> logging.Logger:
    """
    Get or create a logger for the optimizer.

    Parameters
    ----------
    name : str
        Logger name, defaults to "nestynet.optimizer"

    Returns
    -------
    logging.Logger
        Configured logger instance
    """
    return logging.getLogger(name)


def configure_optimizer_logging(
    level: Optional[int] = None,
    verbose: bool = False,
    filename: Optional[str] = None,
    format: Optional[str] = None,
    log_to_console: bool = True
) -> logging.Logger:
    """
    Configure logging for the optimizer.

    Parameters
    ----------
    level : int, optional
        Logging level (e.g., logging.DEBUG, logging.INFO).
        If None and verbose=True, sets to INFO.
        If None and verbose=False, sets to WARNING.
    verbose : bool
        Legacy verbose flag. If True and level is None, sets level to INFO.
    filename : str, optional
        If provided, logs will be written to this file in addition to console.
    format : str, optional
        Custom log format string. If None, uses a sensible default.
    log_to_console : bool
        If False, only logs to file (requires filename to be set).
        Defaults to True for backward compatibility.

    Returns
    -------
    logging.Logger
        Configured logger instance

    Examples
    --------
    >>> # Basic usage with verbose flag (backward compatible)
    >>> logger = configure_optimizer_logging(verbose=True)

    >>> # Configure with explicit level
    >>> logger = configure_optimizer_logging(level=logging.DEBUG)

    >>> # Log to file (with console output)
    >>> logger = configure_optimizer_logging(
    ...     level=logging.INFO,
    ...     filename="optimizer.log"
    ... )

    >>> # Log to file only (no console output)
    >>> logger = configure_optimizer_logging(
    ...     level=logging.INFO,
    ...     filename="optimizer.log",
    ...     log_to_console=False
    ... )

    >>> # Custom format
    >>> logger = configure_optimizer_logging(
    ...     level=logging.INFO,
    ...     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ... )
    """
    logger = get_optimizer_logger()

    # Set level based on verbose flag if not explicitly provided
    if level is None:
        level = logging.INFO if verbose else logging.WARNING

    logger.setLevel(level)

    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()

    # Default format
    if format is None:
        format = "[%(name)s] %(message)s"

    formatter = logging.Formatter(format)

    # Console handler with auto-flush (optional)
    if log_to_console:
        console_handler = FlushingStreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler with auto-flush if requested
    if filename is not None:
        file_handler = FlushingFileHandler(filename)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Prevent propagation to root logger
    logger.propagate = False

    return logger


def flush_all_handlers(logger: Optional[logging.Logger] = None) -> None:
    """
    Manually flush all handlers for a logger.

    This is normally not needed as handlers auto-flush, but can be useful
    before critical operations or to ensure logs are written immediately.

    Parameters
    ----------
    logger : logging.Logger, optional
        Logger to flush. If None, flushes the default optimizer logger.
    """
    if logger is None:
        logger = get_optimizer_logger()

    for handler in logger.handlers:
        handler.flush()


def setup_from_config(cfg) -> logging.Logger:
    """
    Setup logging from an LMConfig object.

    Parameters
    ----------
    cfg : LMConfig
        Configuration object with logging settings

    Returns
    -------
    logging.Logger
        Configured logger instance
    """
    return configure_optimizer_logging(
        level=getattr(cfg, "log_level", None),
        verbose=getattr(cfg, "verbose", False),
        filename=getattr(cfg, "log_file", None),
        format=getattr(cfg, "log_format", None),
        log_to_console=getattr(cfg, "log_to_console", True)
    )

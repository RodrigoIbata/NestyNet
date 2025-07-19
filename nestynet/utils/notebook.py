def in_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython().__class__.__name__
        return shell == "ZMQInteractiveShell"  # Used by Jupyter notebooks
        # return False
    except (NameError, AttributeError, ImportError):
        return False


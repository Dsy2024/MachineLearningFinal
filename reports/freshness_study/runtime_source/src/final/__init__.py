"""Installed entry point; run from the project root."""

def main():
    from src.cli import main as cli
    return cli()

from .cli import main

if __name__ == "__main__":  # guard needed: Windows starts worker processes by re-importing __main__
    raise SystemExit(main())

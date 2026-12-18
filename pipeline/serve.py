"""
serve.py

Starts the web app with the models already loading: model loading begins
in the background, then Streamlit starts in the same process, so the
first visitor no longer waits for it.

    python -m pipeline.serve                      # like 'streamlit run app.py'
    python -m pipeline.serve --server.port=8502   # any Streamlit option works

'streamlit run app.py' still works too; it then loads the models on the first visit.
"""

import sys

from pipeline import config, system


def main():
    system.start_loading()
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(config.REPO_ROOT / "app.py"), *sys.argv[1:]]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()

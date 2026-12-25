"""Flask entry point. Use `flask --app app <command>`, or `python app.py` to serve on 127.0.0.1."""

from sports_predict import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5080, debug=False)

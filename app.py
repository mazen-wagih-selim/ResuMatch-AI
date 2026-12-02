import os
from flask import Flask, send_from_directory
from flask_cors import CORS
from routes.match import match_bp

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frontend')

app = Flask(__name__)
CORS(app)

app.register_blueprint(match_bp)


@app.route('/')
@app.route('/index.html')
def serve_frontend():
    return send_from_directory(FRONTEND_DIR, 'index .html')


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
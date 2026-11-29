from flask import Blueprint, abort, current_app, render_template, url_for
from flask_login import login_required
from PIL import Image as PILImage

from backend.extensions import db
from backend.models import Image
from backend.routes.gallery import find_user_image, get_user_image_or_404, user_image_path

similarity_bp = Blueprint("similarity", __name__, url_prefix="/recherche")


@similarity_bp.get("/")
@similarity_bp.get("/<int:image_id>")
@login_required
def index(image_id=None):
    image = None
    if image_id is not None:
        if not 0 < image_id < 2**63:
            abort(404)
        image = db.one_or_404(db.select(Image).filter_by(id=image_id, is_dataset=True))
    return _render_search(image)


@similarity_bp.get("/personnelle/<int:image_id>")
@login_required
def personal(image_id):
    return _render_search(get_user_image_or_404(image_id), personal=True)


def _render_search(image, personal=False):
    search_endpoint = "cbir_search.searchresource"
    search_url = (
        url_for(search_endpoint) if search_endpoint in current_app.view_functions else None
    )
    feedback_url = url_for("cbir_search.feedbackresource") if search_url else None
    return render_template("similarity.html", image=image, personal=personal,
                           search_url=search_url, feedback_url=feedback_url)


def personal_raw_vector(image_id):
    from backend.routes.search_routes import ApiError

    image = find_user_image(image_id)
    if image is None:
        return None
    try:
        path = user_image_path(image)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ApiError(422, "Le fichier de cette photo est absent ou inaccessible.") from exc

    try:
        from feature_extraction.config import PREPROCESSING_MODES
        from feature_extraction.descriptors import extract_raw_vector
        from feature_extraction.preprocessing import ImageReadError
    except (ImportError, OSError, ValueError) as exc:
        current_app.logger.exception("Chargement de l’extracteur de descripteurs impossible")
        raise ApiError(503, "L’extracteur de descripteurs est indisponible.") from exc

    mode = current_app.config["CBIR_PREPROCESSING_MODE"]
    if mode not in PREPROCESSING_MODES:
        raise ApiError(503, "Le mode de prétraitement du corpus est invalide.")
    try:
        return extract_raw_vector(path, preprocessing_mode=mode)
    except (ImageReadError, ValueError, EOFError, SyntaxError, PILImage.DecompressionBombError) as exc:
        raise ApiError(422, "Le fichier de cette photo est illisible.") from exc

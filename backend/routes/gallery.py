import os
import uuid
import io
import zipfile
from pathlib import Path
from flask import (Blueprint, render_template, request, redirect, url_for,
                   flash, send_file, abort, current_app)
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from PIL import Image as PILImage
from backend.extensions import db
from backend.models import Image
from backend.routes.categories import (user_categories, flat_categories,
                                       descendant_ids, get_category_or_404)

gallery_bp = Blueprint("gallery", __name__, url_prefix="/gallery")


def _allowed(filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def _is_real_image(file_storage):
    """Vérifie que le contenu est vraiment une image (pas seulement l'extension)."""
    try:
        PILImage.open(file_storage.stream).verify()
        return True
    except Exception:
        return False
    finally:
        file_storage.stream.seek(0)


def find_user_image(image_id):
    """Recherche un identifiant dans les images personnelles du compte courant."""
    if not 0 < image_id < 2**63:
        return None
    return db.session.scalar(db.select(Image).filter_by(
        id=image_id, user_id=current_user.id, is_dataset=False
    ))


def get_user_image_or_404(image_id):
    img = find_user_image(image_id)
    if img is None:
        abort(404)
    return img


def user_image_path(image):
    root = Path(current_app.config["UPLOAD_FOLDER"]).resolve()
    path = (root / image.filepath).resolve(strict=True)
    if not path.is_relative_to(root / str(image.user_id)) or not path.is_file():
        raise FileNotFoundError("Le fichier doit appartenir au dossier du compte.")
    return path


@gallery_bp.route("/")
@login_required
def index():
    cats = user_categories()
    current = request.args.get("category", "")
    query = Image.query.filter_by(user_id=current_user.id)
    current_cat = None

    if current == "none":                       # images sans catégorie
        query = query.filter(Image.category_id.is_(None))
    elif current.isdigit():                     # catégorie + ses sous-catégories
        current_cat = get_category_or_404(int(current))
        ids = descendant_ids(current_cat.id, cats) + [current_cat.id]
        query = query.filter(Image.category_id.in_(ids))
    else:
        current = ""

    orders = {"name": Image.filename.asc(), "name-desc": Image.filename.desc()}
    sort = request.args.get("sort", "")
    if sort not in orders:
        sort = ""
    images = query.order_by(orders.get(sort, Image.created_at.desc()), Image.id.desc()).all()
    return render_template("gallery.html", images=images,
                           options=flat_categories(cats),
                           category_names={cat.id: cat.name for cat in cats},
                           current=current, current_cat=current_cat, sort=sort)


@gallery_bp.route("/upload", methods=["POST"])
@login_required
def upload():
    files = request.files.getlist("images")
    cat_id = request.form.get("category_id", type=int)
    if cat_id:
        get_category_or_404(cat_id)             # la catégorie doit être à l'utilisateur
    else:
        cat_id = None

    saved, rejected = 0, []
    for f in files:
        if not f or not f.filename:
            continue
        original = secure_filename(f.filename)
        if not original or not _allowed(original) or not _is_real_image(f):
            rejected.append(f.filename)
            continue

        ext = original.rsplit(".", 1)[-1].lower()
        stored_name = f"{uuid.uuid4().hex}.{ext}"      # nom unique, évite les collisions
        user_dir = os.path.join(current_app.config["UPLOAD_FOLDER"], str(current_user.id))
        os.makedirs(user_dir, exist_ok=True)
        f.save(os.path.join(user_dir, stored_name))

        db.session.add(Image(
            filename=original,
            filepath=os.path.join(str(current_user.id), stored_name),  # relatif à UPLOAD_FOLDER
            user_id=current_user.id,
            category_id=cat_id,
        ))
        saved += 1

    db.session.commit()
    if saved:
        flash(f"{saved} image(s) ajoutée(s).", "success")
    if rejected:
        flash("Fichiers refusés : " + ", ".join(rejected), "warning")
    if not saved and not rejected:
        flash("Aucun fichier sélectionné.", "info")
    return redirect(url_for("gallery.index", category=cat_id))


@gallery_bp.get("/<int:image_id>/descripteurs")
@login_required
def descriptors(image_id):
    image = get_user_image_or_404(image_id)
    endpoint = "cbir_features.extractresource"
    extract_url = url_for(endpoint) if endpoint in current_app.view_functions else None
    return render_template("descriptors.html", image=image, values=None, extract_url=extract_url)


@gallery_bp.get("/<int:image_id>/apercu")
@login_required
def preview(image_id):
    return render_template("gallery_preview.html", image=get_user_image_or_404(image_id))


@gallery_bp.route("/file/<int:image_id>")
@login_required
def serve(image_id):
    """Sert l'image à l'affichage (protégé : seul le propriétaire y accède)."""
    img = get_user_image_or_404(image_id)
    try:
        return send_file(user_image_path(img))
    except (OSError, RuntimeError, ValueError):
        abort(404)


@gallery_bp.route("/download/<int:image_id>")
@login_required
def download(image_id):
    img = get_user_image_or_404(image_id)
    return send_file(os.path.join(current_app.config["UPLOAD_FOLDER"], img.filepath),
                     as_attachment=True, download_name=img.filename)


@gallery_bp.route("/download-multiple", methods=["POST"])
@login_required
def download_multiple():
    ids = request.form.getlist("selected", type=int)
    imgs = Image.query.filter(Image.id.in_(ids), Image.user_id == current_user.id).all()
    if not imgs:
        flash("Aucune image sélectionnée.", "info")
        return redirect(url_for("gallery.index"))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, img in enumerate(imgs):
            path = os.path.join(current_app.config["UPLOAD_FOLDER"], img.filepath)
            if os.path.exists(path):
                z.write(path, arcname=f"{i}_{img.filename}")   # préfixe : évite les doublons
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="images.zip",
                     mimetype="application/zip")


@gallery_bp.route("/delete", methods=["POST"])
@login_required
def delete():
    """Supprime une ou plusieurs images (cases cochées)."""
    ids = request.form.getlist("selected", type=int)
    back = request.form.get("current_filter", "")
    imgs = Image.query.filter(Image.id.in_(ids), Image.user_id == current_user.id).all()

    for img in imgs:
        path = os.path.join(current_app.config["UPLOAD_FOLDER"], img.filepath)
        if os.path.exists(path):
            os.remove(path)                       # supprime le fichier sur disque
        # Les images transformées dérivées perdent leur lien avec l'originale
        Image.query.filter_by(parent_image_id=img.id).update({"parent_image_id": None})
        db.session.delete(img)

    db.session.commit()
    flash(f"{len(imgs)} image(s) supprimée(s).", "success" if imgs else "info")
    return redirect(url_for("gallery.index", category=back or None))

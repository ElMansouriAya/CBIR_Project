from io import BytesIO

from PIL import Image as PILImage

from backend.app import create_app
from backend.extensions import db
from backend.models import Image
from test_dataset import login, storage


def test_gallery_preview_uses_the_protected_image_route(storage):
    app = create_app()
    owner = app.test_client()
    owner_id = login(owner, app)
    photo = BytesIO()
    PILImage.new("RGB", (24, 40), "purple").save(photo, format="PNG")
    original = photo.getvalue()
    photo.seek(0)
    assert owner.post("/gallery/upload", data={"images": (photo, "portrait.png")}).status_code == 302
    with app.app_context():
        image_id = db.session.scalar(db.select(Image.id).filter_by(user_id=owner_id))

    preview_url = f"/gallery/{image_id}/apercu"
    file_url = f"/gallery/file/{image_id}"
    gallery = owner.get("/gallery/").get_data(as_text=True)
    assert f'<a href="{preview_url}" class="tile">' in gallery
    assert f'<a href="{preview_url}">Ouvrir l’image</a>' in gallery
    dashboard = owner.get("/dashboard").get_data(as_text=True)
    assert f'<a href="{preview_url}">' in dashboard
    for page in (gallery, dashboard):
        assert f'src="{file_url}"' in page
    preview = owner.get(preview_url)
    assert preview.status_code == 200 and preview.mimetype == "text/html"
    html = preview.get_data(as_text=True)
    assert "Retour à ma galerie" in html and 'href="/gallery/"' in html
    assert f'src="{file_url}"' in html
    with owner.get(file_url) as response:
        assert response.status_code == 200
        assert response.mimetype == "image/png"
        assert response.data == original

    guest = app.test_client()
    assert guest.get(preview_url).status_code == 302
    assert guest.get(file_url).status_code == 302
    credentials = {"username": "another-user", "password": "another-password"}
    assert guest.post("/register", data={
        **credentials, "email": "other@example.com", "confirm": credentials["password"],
    }).status_code == 302
    assert guest.post("/login", data=credentials).status_code == 302
    assert guest.get(preview_url).status_code == 404
    assert guest.get(file_url).status_code == 404

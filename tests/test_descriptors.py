from io import BytesIO

import numpy as np
import pytest
from PIL import Image as PILImage

from backend.app import create_app
from backend.cbir_config import BLOCKS, N_DIMS
from backend.extensions import db
from backend.models import Image
from backend.services.descriptors import descriptor_values
from scripts.import_dataset import main

from test_dataset import login, make_mapping, storage, write_mapping


DESCRIPTOR_HEADINGS = (
    "Histogramme HSV", "Couleurs dominantes", "Moments de couleur",
    "GLCM par angle", "Histogramme LBP",
)


def make_descriptor_vector(hue):
    vector = np.zeros(N_DIMS, dtype=np.float32)
    start, _ = BLOCKS["hsv_hist"]
    vector[start + int(hue * 8) * 16 + 15] = 1
    start, end = BLOCKS["color_moments"]
    vector[start:end] = [hue, 0, 0, 1, 0, 0, 1, 0, 0]
    start, end = BLOCKS["dominant_colors"]
    vector[start:end] = [hue, 1, 1, hue, 0.9, 0.8, hue, 0.7, 0.6]
    start, end = BLOCKS["glcm"]
    vector[start:end] = [0] * 4 + [1] * 12
    start, _ = BLOCKS["lbp"]
    vector[start + 8] = 1
    return vector


def test_descriptors_require_login_and_match_ghim_id_not_row_number(storage):
    dataset, mapping = storage
    rows = make_mapping(storage, [(9525, "sea shores"), (7, "aircraft")])
    for row, color in zip(rows, ("blue", "red")):
        PILImage.new("RGB", (16, 12), color=color).save(dataset.parent / row["path"])
    np.save(mapping.with_name("descriptors_raw.npy"),
            np.stack([make_descriptor_vector(2 / 3), make_descriptor_vector(0)]))
    main([])
    app = create_app()
    client = app.test_client()
    url = "/dataset/9525/descripteurs"
    response = client.get(url)
    assert response.status_code == 302
    assert response.location.startswith("/login?")
    user_id = login(client, app)

    library = client.get("/dataset/").get_data(as_text=True)
    assert f'href="{url}"' in library
    assert "Voir les descripteurs" in library

    response = client.get(url)
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert 'src="/dataset/file/9525"' in page
    assert "sea shores" in page
    assert "#0000FF" in page
    assert "#FF0000" not in page
    assert "#FF0000" in client.get("/dataset/7/descripteurs").get_data(as_text=True)
    assert page.count('class="descriptor-bin"') == 128
    assert page.count('class="descriptor-hsv-line"') == 3
    assert page.count('class="descriptor-hsv-area"') == 3
    assert page.count('class="descriptor-hsv-point"') == 16
    assert 'aria-label="225° ≤ H &lt; 270°, 100,0 %"' in page
    assert 'aria-label="75 % ≤ S ≤ 100 %, 100,0 %"' in page
    assert 'aria-label="75 % ≤ V ≤ 100 %, 100,0 %"' in page
    assert "Valeurs des 128 cases conjointes" in page
    assert page.count("<meter ") == 10
    for heading in DESCRIPTOR_HEADINGS:
        assert heading in page
    with client.get("/dataset/file/9525") as jpeg:
        assert jpeg.data == (dataset / "sea shores/9525.jpg").read_bytes()

    with app.app_context():
        db.session.add(Image(id=3, filename="private.jpg", filepath="private.jpg", user_id=user_id))
        db.session.commit()
    assert client.get("/dataset/3/descripteurs").status_code == 404


@pytest.mark.parametrize("reason", ["missing_matrix", "different_image", "invalid_histogram"])
def test_descriptors_unavailable_keep_image_summary(storage, reason):
    _, mapping = storage
    rows = make_mapping(storage, [(7, "aircraft")])
    main([])
    if reason != "missing_matrix":
        vector = make_descriptor_vector(0)
        if reason == "different_image":
            rows[0]["path"] = "dataset/aircraft/other.jpg"
            write_mapping(storage, rows)
        else:
            start, end = BLOCKS["hsv_hist"]
            vector[start:end] = 0
        np.save(mapping.with_name("descriptors_raw.npy"), vector[None, :])

    app = create_app()
    client = app.test_client()
    login(client, app)
    page = client.get("/dataset/7/descripteurs")
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert 'src="/dataset/file/7"' in html
    assert "aircraft" in html
    assert "Les descripteurs sont indisponibles pour cette image" in html
    assert "Histogramme HSV" not in html


def test_hsv_percentages_sum_the_joint_bins_along_the_other_axes():
    vector = make_descriptor_vector(0)
    joint = np.zeros((8, 4, 4), dtype=np.float32)
    joint[0, 0, 1] = 0.125
    joint[1, 2, 1] = 0.25
    joint[1, 3, 2] = 0.125
    joint[5, 1, 3] = 0.5
    start, end = BLOCKS["hsv_hist"]
    vector[start:end] = joint.ravel()

    assert descriptor_values(vector)["hsv_percent"] == {
        "h": [12.5, 37.5, 0, 0, 0, 50, 0, 0],
        "s": [12.5, 50, 25, 12.5],
        "v": [0, 37.5, 12.5, 50],
    }


def test_personal_descriptor_page_uses_the_protected_extraction_api(storage):
    app = create_app()
    owner = app.test_client()
    user_id = login(owner, app)
    y, x = np.indices((24, 32))
    pixels = np.stack((x * 8, y * 10, (x + y) * 4), axis=-1).astype(np.uint8)
    photo = BytesIO()
    PILImage.fromarray(pixels).save(photo, format="PNG")
    photo.seek(0)
    assert owner.post("/gallery/upload", data={"images": (photo, "photo-test.png")}).status_code == 302
    with app.app_context():
        image_id = db.session.scalar(db.select(Image.id).filter_by(user_id=user_id))

    url = f"/gallery/{image_id}/descripteurs"
    assert app.test_client().get(url).status_code == 302
    gallery = owner.get("/gallery/").get_data(as_text=True)
    assert f'href="{url}"' in gallery and "Voir les descripteurs" in gallery
    page = owner.get(url)
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "photo-test.png" in html
    assert f'src="/gallery/file/{image_id}"' in html
    assert 'data-extract-url="/api/features/extract"' in html
    assert f'data-image-id="{image_id}"' in html

    endpoint = "/api/features/extract"
    fragment = owner.post(endpoint, json={"image_id": image_id}, headers={"Accept": "text/html"})
    assert fragment.status_code == 200 and fragment.mimetype == "text/html"
    content = fragment.get_data(as_text=True)
    assert all(heading in content for heading in DESCRIPTOR_HEADINGS)
    assert content.count('class="descriptor-hsv-line"') == 3
    assert content.count('class="descriptor-hsv-point"') == 16
    assert content.count('class="descriptor-bin"') == 128
    assert owner.post(endpoint, json={"image_id": image_id}).json["dimensions"] == N_DIMS

    other = app.test_client()
    credentials = {"username": "another-user", "password": "another-password"}
    assert other.post("/register", data={
        **credentials, "email": "other@example.com", "confirm": credentials["password"],
    }).status_code == 302
    assert other.post("/login", data=credentials).status_code == 302
    assert other.get(url).status_code == 404
    assert other.post(endpoint, json={"image_id": image_id}, headers={"Accept": "text/html"}).status_code == 404

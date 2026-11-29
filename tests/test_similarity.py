from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PILImage

from backend.app import create_app
from backend.cbir_config import N_DIMS
from backend.config import Config
from backend.extensions import db
from backend.models import Image, SearchCount
from feature_extraction.descriptors import extract_raw_vector
from scripts.import_dataset import main

from test_dataset import login, make_mapping, storage, write_mapping


def test_ghim_search_and_feedback_keep_result_ids_and_order(storage):
    dataset, mapping = storage
    rows = make_mapping(storage, [(401, "ships"), (20, "ships"), (9525, "yacht")])
    for row, color in zip(rows, ("blue", "red", "green")):
        PILImage.new("RGB", (16, 12), color=color).save(dataset.parent / row["path"])
    vectors = np.repeat(np.array([[0], [1], [5]], dtype=np.float32), N_DIMS, axis=1)
    np.save(mapping.with_name("descriptors_raw.npy"), vectors)
    main([])

    app = create_app()
    client = app.test_client()
    assert client.get("/recherche/").status_code == 302
    assert client.get("/recherche/401").status_code == 302
    user_id = login(client, app)
    with app.app_context():
        db.session.add(Image(id=3, filename="personal.jpg", filepath="personal.jpg", user_id=user_id))
        db.session.commit()
    assert client.get("/recherche/3").status_code == 404
    assert "Ouvrir la bibliothèque GHIM" in client.get("/recherche/").get_data(as_text=True)

    library = client.get("/dataset/").get_data(as_text=True)
    assert 'href="/recherche/401"' in library
    assert "Trouver des images similaires" in library
    page = client.get("/recherche/401").get_data(as_text=True)
    for expected in ('src="/dataset/file/401"', 'data-query-id="401"',
                     'data-search-url="/api/search"', 'data-feedback-url="/api/feedback"'):
        assert expected in page

    search = client.post("/api/search", json={"query_image_id": 401, "exclude_query": True})
    assert search.status_code == 200
    assert search.json["iteration"] == 1
    assert [item["image_id"] for item in search.json["results"]] == [20, 9525]
    feedback = client.post("/api/feedback", json={
        "session_id": search.json["session_id"],
        "relevant_ids": [9525],
    })
    assert feedback.status_code == 200
    assert feedback.json["session_id"] == search.json["session_id"]
    assert feedback.json["iteration"] == 2
    assert [item["image_id"] for item in feedback.json["results"]] == [9525, 20]
    result = feedback.json["results"][0]
    assert result["category"] == "yacht"
    with client.get(f"/dataset/file/{result['image_id']}") as thumbnail:
        assert thumbnail.status_code == 200
        assert thumbnail.data == (dataset / "yacht/9525.jpg").read_bytes()


def test_search_page_remains_accessible_without_descriptors(storage):
    make_mapping(storage, [(401, "ships")])
    main([])
    app = create_app()
    client = app.test_client()
    login(client, app)
    response = client.get("/recherche/401")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "Le moteur de recherche est indisponible" in page
    assert 'src="/dataset/file/401"' in page
    assert "similarity.js" not in page
    assert client.post("/api/search", json={"query_image_id": 401}).status_code == 404


@pytest.fixture
def personal_search(storage, monkeypatch):
    dataset, mapping = storage
    monkeypatch.setattr(Config, "CBIR_PREPROCESSING_MODE", "stretch")
    rows = make_mapping(storage, [(10, "ships"), (20, "yacht"), (21, "aircraft")])
    paths = [dataset.parent / row["path"] for row in rows]
    for path, color in zip(paths, ("blue", "red", "green")):
        PILImage.new("RGB", (16, 12), color=color).save(path)
    vectors = [extract_raw_vector(path, preprocessing_mode="stretch") for path in paths]
    np.save(mapping.with_name("descriptors_raw.npy"), np.stack(vectors))

    # The SQLite personal image will receive ID 21, also present in the search index.
    partial_mapping = mapping.with_name("partial_mapping.json")
    write_mapping((dataset, partial_mapping), rows[:2])
    main(["--mapping", str(partial_mapping)])

    app = create_app()
    owner = app.test_client()
    user_id = login(owner, app)
    upload = owner.post("/gallery/upload", data={"images": (BytesIO(paths[0].read_bytes()), "copy.jpg")})
    assert upload.status_code == 302
    with app.app_context():
        image = db.session.execute(db.select(Image).filter_by(user_id=user_id)).scalar_one()
        assert image.id == 21 and not image.is_dataset
        uploaded_path = Path(app.config["UPLOAD_FOLDER"]) / image.filepath
    assert uploaded_path.read_bytes() == paths[0].read_bytes()
    return app, owner, user_id, uploaded_path


def test_personal_similarity_uses_uploaded_pixels_and_keeps_feedback_private(personal_search):
    app, owner, user_id, _ = personal_search
    url = "/recherche/personnelle/21"
    options = {"personal_image_id": 21, "exclude_query": True}
    anonymous = app.test_client()
    assert anonymous.get(url).status_code == 302
    assert anonymous.post("/api/search", json=options).status_code == 302

    gallery = owner.get("/gallery/").get_data(as_text=True)
    assert f'href="{url}"' in gallery
    page = owner.get(url)
    assert page.status_code == 200
    assert 'src="/gallery/file/21"' in page.get_data(as_text=True)

    search = owner.post("/api/search", json=options)
    assert search.status_code == 200
    assert search.json["iteration"] == 1
    results = search.json["results"]
    assert (results[0]["image_id"], results[0]["category"]) == (10, "ships")
    assert results[0]["distance"] == pytest.approx(0, abs=1e-8)
    assert {item["image_id"] for item in results} == {10, 20, 21}

    feedback = {"session_id": search.json["session_id"], "relevant_ids": [10]}
    other = app.test_client()
    credentials = {"username": "another-user", "password": "another-password"}
    assert other.post("/register", data={
        **credentials, "email": "another@example.com", "confirm": credentials["password"],
    }).status_code == 302
    assert other.post("/login", data=credentials).status_code == 302
    assert other.get(url).status_code == 404
    denied = other.post("/api/search", json=options)
    assert denied.status_code == 404
    assert denied.json["error"] == "Photo personnelle introuvable."
    assert other.post("/api/feedback", json=feedback).status_code == 404

    refinement = owner.post("/api/feedback", json=feedback)
    assert refinement.status_code == 200
    assert refinement.json["session_id"] == feedback["session_id"]
    assert refinement.json["iteration"] == 2
    with app.app_context():
        assert db.session.get(SearchCount, user_id).total == 1

    indexed_query = owner.post("/api/search", json={"query_image_id": 21})
    assert indexed_query.status_code == 200
    assert indexed_query.json["results"][0]["image_id"] == 21


def test_personal_similarity_rejects_unavailable_photos(personal_search):
    app, owner, user_id, uploaded_path = personal_search
    assert owner.get("/recherche/personnelle/999").status_code == 404
    for image_id in (999, 10):
        missing = owner.post("/api/search", json={"personal_image_id": image_id})
        assert missing.status_code == 404
        assert missing.json["error"] == "Photo personnelle introuvable."

    query = {"personal_image_id": 21}
    assert owner.post("/api/search", json={**query, "query_image_id": 10}).status_code == 400
    assert owner.post("/api/search", json={**query, "scope": 26}).status_code == 400

    uploaded_path.unlink()
    absent = owner.post("/api/search", json=query)
    assert absent.status_code == 422
    assert "absent" in absent.json["error"]

    uploaded_path.write_bytes(b"not an image")
    unreadable = owner.post("/api/search", json=query)
    assert unreadable.status_code == 422
    assert "illisible" in unreadable.json["error"]
    with app.app_context():
        assert db.session.get(SearchCount, user_id) is None

from pathlib import Path
from struct import error as StructError

from PIL import Image as PILImage


IMAGE_MIMETYPES = {"JPEG": "image/jpeg", "PNG": "image/png"}


def resolve_dataset_image(dataset_folder, relative_path):
    """Résout un chemin d'image stocké relativement au dossier dataset."""
    parts = relative_path.split("/")
    if (
        "\\" in relative_path
        or ":" in relative_path
        or any(ord(char) < 32 for char in relative_path)
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ValueError("chemin relatif au dataset attendu")

    root = Path(dataset_folder).resolve()
    path = root.joinpath(*parts).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("le chemin doit désigner un fichier dans le dataset")
    return path


def resolve_dataset_jpeg(dataset_folder, relative_path):
    """Résout le chemin d'un aperçu dont le nom se termine par .jpg ou .jpeg."""
    if Path(relative_path).suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError("chemin JPEG relatif au dataset attendu")
    return resolve_dataset_image(dataset_folder, relative_path)


def dataset_image_mimetype(path, *, validate=False):
    """Détermine le type réel et vérifie le décodage complet à l'import."""
    formats = tuple(IMAGE_MIMETYPES)
    try:
        with PILImage.open(path, formats=formats) as image:
            mimetype = IMAGE_MIMETYPES.get(image.format)
            if mimetype is None:
                raise ValueError(f"format d'image non pris en charge : {image.format}")
            if validate:
                image.verify()
        if validate:
            # Pillow exige de rouvrir l'image après verify() pour décoder les pixels.
            with PILImage.open(path, formats=formats) as image:
                image.load()
    except (OSError, SyntaxError, EOFError, StructError, PILImage.DecompressionBombError) as exc:
        raise ValueError(f"image JPEG ou PNG illisible : {exc}") from exc
    return mimetype

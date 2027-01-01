"""Blueprint Flask-RESTful autonome : POST /search pour les modèles 3D.

Le format est celui de CONTRAT_3D.md, section 8. Le membre 2 l'enregistre dans
l'application :

    from backend.services.search_3d import load_engine_3d
    from backend.routes.search_3d_routes import create_search_3d_blueprint

    engine_3d = load_engine_3d(app.config["FEATURES_3D_FOLDER"])
    bp = create_search_3d_blueprint(engine_3d, auth_decorators=[login_required])
    app.register_blueprint(bp, url_prefix="/api/3d")

Codes de réponse : 200 succès ; 400 requête invalide ; 404 modèle inconnu. Le code
d'un accès sans connexion dépend du décorateur d'authentification fourni.
"""
from flask import Blueprint
from flask_restful import Api, Resource

from backend.routes.search_routes import ApiError, _api_errors, _is_int, _json_object
from backend.services.search_3d import check_descriptors
from shape3d import config


class Search3DResource(Resource):
    def __init__(self, engine):
        self.engine = engine

    @_api_errors
    def post(self):
        data = _json_object()

        query_id = data.get("query_model_id")
        if not _is_int(query_id):
            raise ApiError(400, "query_model_id (entier) obligatoire")

        # Un champ facultatif absent ou null prend sa valeur par défaut.
        scope = data.get("scope")
        if scope is None:
            scope = config.SCOPE
        try:
            descriptors = check_descriptors(data.get("descriptors"))
            results = self.engine.search(
                query_id, descriptors=descriptors, scope=scope, exclude_query=True
            )
        except ValueError as e:
            raise ApiError(400, str(e)) from e
        except KeyError:
            raise ApiError(404, f"Modèle inconnu : {query_id}") from None

        return {
            "query_model_id": query_id,
            "descriptors": descriptors,
            "results": results,
        }


def create_search_3d_blueprint(engine, auth_decorators=None):
    """Crée le blueprint de la recherche 3D.

    auth_decorators : liste de décorateurs appliqués à l'endpoint (par exemple
    `flask_login.login_required`). Sans eux, l'endpoint est public.
    """
    blueprint = Blueprint("search_3d", __name__)
    api = Api(blueprint, decorators=list(auth_decorators or []))
    api.add_resource(Search3DResource, "/search", resource_class_kwargs={"engine": engine})
    return blueprint

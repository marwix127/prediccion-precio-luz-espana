import requests

RESOURCE_ID = "pega-aqui-el-id"
r = requests.get(
    "https://catalogodatos.cnmc.es/api/3/action/datastore_search",
    params={"resource_id": RESOURCE_ID, "sort": "fecha_de_negociacion desc", "limit": 5},
    timeout=30,
)
r.raise_for_status()
for fila in r.json()["result"]["records"]:
    print(fila)
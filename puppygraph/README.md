# Curie graph on PuppyGraph (local)

The Streamlit app runs GraphRAG on an in-memory networkx graph, because Streamlit Community Cloud
cannot host a graph server. This folder runs the **same graph** on PuppyGraph's free Developer
Edition (Docker), which reads tables in place and serves them over openCypher and Gremlin.

```
curie/graph.py  ->  puppygraph/export.py  ->  init.sql (PostgreSQL tables)  +  schema.json (node/edge mapping)
```

## Run it

```bash
python -m puppygraph.export                     # from the repo root (files are already committed)
cd puppygraph && docker compose up -d           # Postgres loads init.sql on first start
curl -XPOST -H "content-type: application/json" --data-binary @schema.json \
     --user "puppygraph:puppygraph123" localhost:8081/schema
```

Open http://localhost:8081 (user `puppygraph`), go to the query console, and run anything in
`queries.cypher`. Or run `python gremlin_demo.py` for Gremlin.

The schema follows PuppyGraph 1.0's PostgreSQL tutorial format. If your PuppyGraph version rejects it,
load the tables with the Schema Builder in the Web UI instead: every node table has an `id` column and
every edge table has `id`, `from_id` and `to_id`.

## Graph

| Nodes | Edges |
|---|---|
| Company, Location, Role, Skill, Posting, Signal, Brief | HQ_IN, HAS_HUB, HIRES, NEEDS, ADJACENT_TO, SUPPLY_IN, POSTED, FOR_ROLE, LOCATED_IN, REQUIRES, ABOUT, AT, COVERS_ROLE, COVERS_LOCATION |

`COVERS` from the app is split into `COVERS_ROLE` and `COVERS_LOCATION`, since each PuppyGraph edge label has
one source and one target label. All data is simulated. The passwords here are local defaults: change them
before running on a machine others can reach.

## Why this matters for Curie

Draup's data is already a graph (companies, locations, roles, skills, signals). A zero-ETL graph layer over
the existing warehouse would let Curie's agents run multi-hop queries (competitors for the same talent,
reskilling paths, signals near a client's hubs) as tools, instead of approximating them with vector search.

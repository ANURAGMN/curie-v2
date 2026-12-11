"""Query the Curie graph on PuppyGraph over Gremlin.  pip install gremlinpython"""
from gremlin_python.driver.driver_remote_connection import DriverRemoteConnection
from gremlin_python.process.anonymous_traversal import traversal
from gremlin_python.process.graph_traversal import __

g = traversal().with_remote(DriverRemoteConnection(
    "ws://localhost:8182/gremlin", "g", username="puppygraph", password="puppygraph123"))

print("Nodes:", g.V().count().next(), "Edges:", g.E().count().next())

# Who posts Pricing Analyst roles in Kraków?
print(g.V().has("Role", "name", "Pricing Analyst").in_("FOR_ROLE")
       .where(__.out("LOCATED_IN").has("name", "Kraków"))
       .in_("POSTED").values("name").dedup().to_list())

# Skill adjacency path from Kubernetes to LLM Evaluation
print(g.V().has("Skill", "name", "Kubernetes")
       .repeat(__.both("ADJACENT_TO").simple_path()).until(__.has("name", "LLM Evaluation")).limit(1)
       .path().by("name").next())

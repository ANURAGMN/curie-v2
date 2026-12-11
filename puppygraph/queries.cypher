// Curie graph on PuppyGraph: paste into the Web UI query console (openCypher).
// Same patterns as the GraphRAG tab in the Streamlit app.

// 1. Who is hiring a Pricing Analyst in Kraków, and at what band? (multi-hop: company -> posting -> role + location)
MATCH (c:Company)-[:POSTED]->(p:Posting)-[:FOR_ROLE]->(:Role {name: 'Pricing Analyst'}),
      (p)-[:LOCATED_IN]->(:Location {name: 'Kraków'})
RETURN c.name, p.title, p.salary_low_usd, p.salary_high_usd;

// 2. Competitors for the same talent as Transitly (shared hubs AND shared hiring roles)
MATCH (c:Company {name: 'Transitly'})-[:HAS_HUB]->(l:Location)<-[:HAS_HUB]-(o:Company),
      (c)-[:HIRES]->(r:Role)<-[:HIRES]-(o)
RETURN o.name AS competitor, collect(DISTINCT l.name) AS shared_hubs, collect(DISTINCT r.name) AS shared_roles;

// 3. Reskilling: skills a Product Manager needs that a Data Scientist lacks, and the bridge skill
MATCH (:Role {name: 'Product Manager'})-[:NEEDS]->(t:Skill)
WHERE NOT (:Role {name: 'Data Scientist'})-[:NEEDS]->(t)
OPTIONAL MATCH (:Role {name: 'Data Scientist'})-[:NEEDS]->(s:Skill)-[:ADJACENT_TO]-(t)
RETURN t.name AS skill_to_learn, collect(s.name) AS bridges, t.supply_gap_index;

// 4. Competitor signals in Transitly's hub cities
MATCH (c:Company {name: 'Transitly'})-[:HAS_HUB]->(l:Location)<-[:AT]-(s:Signal)-[:ABOUT]->(o:Company)
WHERE o <> c
RETURN s.date, o.name, l.name, s.kind, s.text ORDER BY s.date DESC;

// 5. Cheapest deep GenAI talent pools (talent pool per dollar of median salary)
MATCH (:Role {name: 'GenAI Engineer'})-[e:SUPPLY_IN]->(l:Location)
RETURN l.name, e.talent_pool, e.median_salary_usd, e.attrition_pct
ORDER BY e.talent_pool * 1.0 / e.median_salary_usd DESC LIMIT 5;

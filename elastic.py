from elasticsearch import Elasticsearch

es = Elasticsearch("http://localhost:9200")

es.index(index="books", document={"title": "Snow Crash"})
res = es.search(index="books", query={"match": {"title": "snow"}})
print(res)

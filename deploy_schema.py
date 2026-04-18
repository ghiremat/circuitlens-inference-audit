import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()

dsn = os.environ["DATABASE_URL"]
conn = psycopg2.connect(dsn)
cur = conn.cursor()

with open("db/schema.sql", "r") as f:
    schema = f.read()

cur.execute(schema)
conn.commit()

cur.execute(
    "SELECT table_name FROM information_schema.tables "
    "WHERE table_schema = 'public' AND table_name LIKE 'inference_audit%%' "
    "ORDER BY table_name"
)
for row in cur.fetchall():
    print(f"Table: {row[0]}")

cur.execute(
    "SELECT indexname FROM pg_indexes "
    "WHERE tablename LIKE 'inference_audit%%' ORDER BY indexname"
)
for row in cur.fetchall():
    print(f"Index: {row[0]}")

conn.close()
print("Schema deployed successfully")

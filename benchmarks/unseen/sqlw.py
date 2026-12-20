"""Format and split a batch of SQL statements with sqlparse."""
import random
import sqlparse

random.seed(3)
cols = ["id", "name", "price", "created_at", "user_id", "qty", "status"]
tabs = ["orders", "users", "items", "payments"]
stmts = []
for i in range(4000):
    c = ", ".join(random.sample(cols, 4))
    t1, t2 = random.sample(tabs, 2)
    stmts.append(f"select {c} from {t1} a join {t2} b on a.id=b.{random.choice(cols)} "
                 f"where a.qty > {i} and b.status in ('x','y') order by a.{random.choice(cols)} desc limit {i % 50};")
text = "\n".join(stmts)
out = sqlparse.format(text, reindent=True, keyword_case="upper")
parts = sqlparse.split(text)
print(len(out), sum(len(p) for p in parts), out.count("JOIN"))

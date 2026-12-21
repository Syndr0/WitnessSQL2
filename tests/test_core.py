"""Normalization, delta alignment, symbolic witnesses and D0 slicing on a toy database."""
import unittest

from fixtures import make_d0
from witnesssql import db, delta, sqlnorm, synth


def norm(d0, q):
    return sqlnorm.normalize(q, db.schema_of(d0))


def deltas(d0, a, b):
    return delta.diff(norm(d0, a), norm(d0, b))


def synth_pair(d0, a, b, **kw):
    ta, tb = norm(d0, a), norm(d0, b)
    return synth.synthesize(d0, ta, tb, None, synth.Config(**kw))


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d0 = make_d0()

    def test_aliases_and_inner_joins_are_canonical(self):
        d0 = self.d0
        a = norm(d0, "SELECT c.name FROM customer c JOIN orders o ON o.cid = c.id WHERE o.qty > 1")
        b = norm(d0, "SELECT customer.name AS n FROM orders AS x INNER JOIN customer ON customer.id = x.cid "
                     "WHERE 1 < x.qty")
        assert sqlnorm.sql(a).count("CROSS JOIN") == 1
        assert {d.slot for d in delta.diff(a, b)} <= {"block"} or len(delta.diff(a, b)) <= 1


    def test_normalization_preserves_results(self):
        d0 = self.d0
        qs = ["SELECT c.name FROM customer c LEFT JOIN orders o ON o.cid = c.id AND o.status = 'paid' WHERE c.vip = 1",
              "WITH t AS (SELECT cid, SUM(amount) s FROM orders GROUP BY cid) SELECT name FROM customer, t "
              "WHERE t.cid = customer.id ORDER BY s DESC LIMIT 1",
              "SELECT name FROM customer WHERE id IN (SELECT cid FROM orders WHERE amount > 30)"]
        for q in qs:
            assert db.same(db.run(d0, q), db.run(d0, sqlnorm.sql(norm(d0, q))))


    # ---------------------------------------------------------------- deltas

    def test_where_replace_is_one_localized_delta(self):
        d0 = self.d0
        ds = deltas(d0, "SELECT name FROM customer WHERE city = 'Paris' AND vip = 1",
                    "SELECT name FROM customer WHERE city = 'Paris' AND vip >= 1")
        assert [(d.slot, d.op) for d in ds] == [("where", "replace")]


    def test_added_table_travels_with_its_join_condition(self):
        d0 = self.d0
        ds = deltas(d0, "SELECT customer.name FROM customer WHERE customer.vip = 1",
                    "SELECT c.name FROM customer c JOIN orders o ON o.cid = c.id WHERE c.vip = 1")
        assert [(d.slot, d.op) for d in ds] == [("from", "add")]
        t = delta.apply(norm(d0, "SELECT customer.name FROM customer WHERE customer.vip = 1"), ds[0])
        assert not delta.dangling(t)
        assert db.same(db.run(d0, sqlnorm.sql(t)),
                       db.run(d0, "SELECT c.name FROM customer c JOIN orders o ON o.cid = c.id WHERE c.vip = 1"))


    def test_nested_subquery_delta_has_a_path(self):
        d0 = self.d0
        ds = deltas(d0, "SELECT name FROM customer WHERE id IN (SELECT cid FROM orders WHERE amount > 30)",
                    "SELECT name FROM customer WHERE id IN (SELECT cid FROM orders WHERE amount >= 30)")
        assert len(ds) == 1 and ds[0].path and ds[0].slot == "where"


    def test_applying_all_deltas_reaches_the_alternative(self):
        d0 = self.d0
        a = norm(d0, "SELECT name FROM customer WHERE vip = 1")
        b = norm(d0, "SELECT name, city FROM customer WHERE vip = 1 AND city IS NOT NULL")
        cur = a
        for _ in range(5):
            ds = delta.diff(cur, b)
            if not ds:
                break
            cur = delta.apply(cur, ds[0])
        assert sqlnorm.sql(cur) == sqlnorm.sql(b)


    # ---------------------------------------------------------------- witnesses (SMT only, so D0 cannot help)

    def test_boundary_witness(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT oid FROM orders WHERE qty > 2", "SELECT oid FROM orders WHERE qty >= 2", use_d0=False)
        assert r.status == "witness" and r.witness.source == "smt"
        assert not db.same(r.witness.out_a, r.witness.out_b)


    def test_left_join_witness_keeps_unmatched_row(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT c.name, COUNT(o.oid) FROM customer c JOIN orders o ON o.cid = c.id GROUP BY c.id",
                       "SELECT c.name, COUNT(o.oid) FROM customer c LEFT JOIN orders o ON o.cid = c.id GROUP BY c.id",
                       use_d0=False)
        assert r.status == "witness"
        assert any(row[1] == 0 for row in r.witness.out_b)


    def test_count_star_versus_count_column_needs_null(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT COUNT(*) FROM orders", "SELECT COUNT(amount) FROM orders", use_d0=False)
        assert r.status == "witness"
        assert any(x["amount"] is None for x in r.witness.rows["orders"])


    def test_integer_division(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT qty / 2 FROM orders", "SELECT CAST(qty AS REAL) / 2 FROM orders", use_d0=False)
        assert r.status == "witness"


    def test_like_is_case_insensitive_but_equality_is_not(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT oid FROM orders WHERE status = 'paid'",
                       "SELECT oid FROM orders WHERE status LIKE 'paid'", use_d0=False)
        assert r.status == "witness"
        assert any(x["status"] != "paid" and x["status"].lower() == "paid" for x in r.witness.rows["orders"])


    def test_max_subquery_versus_limit_one_needs_a_tie(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT oid FROM orders WHERE amount = (SELECT MAX(amount) FROM orders)",
                       "SELECT oid FROM orders ORDER BY amount DESC LIMIT 1", use_d0=False)
        assert r.status == "witness"      # a tie, or a NULL maximum


    def test_bounded_proof_for_equivalent_edit(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT DISTINCT name FROM customer WHERE vip = 1",
                       "SELECT name FROM customer WHERE 1 = vip", use_d0=False)
        assert r.status == "equivalent"


    def test_foreign_keys_hold_in_synthesized_witness(self):
        d0 = self.d0
        r = synth_pair(d0, "SELECT i.sku FROM item i JOIN orders o ON o.oid = i.oid WHERE o.qty > 1",
                       "SELECT i.sku FROM item i JOIN orders o ON o.oid = i.oid WHERE o.qty >= 1", use_d0=False)
        assert r.status == "witness"
        oids = {o["oid"] for o in r.witness.rows.get("orders", [])}
        assert all(i["oid"] in oids for i in r.witness.rows.get("item", []))


    # ---------------------------------------------------------------- D0 slicing and site trace

    def test_d0_slice_is_real_and_minimal(self):
        d0 = self.d0
        a = norm(d0, "SELECT name FROM customer WHERE vip = 1 OR city = 'Rome'")
        b = norm(d0, "SELECT name FROM customer WHERE vip = 1")
        ds = delta.diff(a, b)
        site = delta.site_query(a, ds[0])
        r = synth.synthesize(d0, a, delta.apply(a, ds[0]), site, synth.Config(use_smt=False))
        assert r.status == "witness" and r.witness.source == "d0"
        assert r.witness.rows == {"customer": [{"id": 2, "name": "Bob", "city": "Rome", "vip": 0}]}
        assert r.witness.site_rows and r.witness.site_rows[0]["customer"]["name"] == "Bob"


    def test_slice_adds_foreign_key_parents(self):
        d0 = self.d0
        a = norm(d0, "SELECT i.sku FROM item i, orders o WHERE o.oid = i.oid AND o.amount > 60")
        b = norm(d0, "SELECT i.sku FROM item i, orders o WHERE o.oid = i.oid")
        r = synth.synthesize(d0, a, b, None, synth.Config(use_smt=False))
        assert r.status == "witness"
        assert {o["oid"] for o in r.witness.rows["orders"]} >= {i["oid"] for i in r.witness.rows["item"]}
        assert {c["id"] for c in r.witness.rows["customer"]} >= {o["cid"] for o in r.witness.rows["orders"]}


if __name__ == "__main__":
    unittest.main()

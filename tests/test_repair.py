"""The DeltaRepair loop with an oracle judge (toy database only): composition, pruning and counterexamples."""
import unittest

from fixtures import make_d0
from witnesssql import db, repair, sqlnorm


class Oracle:
    """Stands in for the LLM: prefers the version whose witness result matches a reference query."""

    def __init__(self, reference):
        self.reference, self.calls = reference, 0

    def install(self, sess):
        def judge(cur, new, d, w, tables):
            self.calls += 1
            sess.calls += 1
            outs = db.outputs(sess.schema, w.rows, [self.reference, sqlnorm.sql(cur), sqlnorm.sql(new)])
            if db.same(outs[0], outs[2]):
                return "new"
            if db.same(outs[0], outs[1]):
                return "cur"
            return "either"
        sess.judge = judge


def session(d0, reference, **kw):
    s = repair.Session(d0, dict(question_id=0, question="q", evidence=""), lambda ts: "", None, repair.Settings(**kw))
    oracle = Oracle(reference)
    oracle.install(s)
    return s, oracle


class Repair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d0 = make_d0()
        cls.schema = db.schema_of(cls.d0)

    def norm(self, q):
        return sqlnorm.normalize(q, self.schema)

    def test_edits_from_two_candidates_compose_into_a_new_query(self):
        champion = self.norm("SELECT name FROM customer WHERE vip = 1")
        alts = [self.norm("SELECT name, city FROM customer WHERE vip = 1"),
                self.norm("SELECT name FROM customer WHERE vip >= 0")]
        reference = "SELECT name, city FROM customer WHERE vip >= 0"
        sess, _ = session(self.d0, reference)
        final = repair.repair(sess, champion, alts)
        self.assertTrue(db.same(db.run(self.d0, sqlnorm.sql(final)), db.run(self.d0, reference)))
        self.assertNotIn(sqlnorm.sql(final), {sqlnorm.sql(a) for a in alts})

    def test_equivalent_edit_is_pruned_without_a_judge_call(self):
        champion = self.norm("SELECT name FROM customer WHERE vip = 1")
        alts = [self.norm("SELECT DISTINCT name FROM customer WHERE 1 = vip")]
        sess, oracle = session(self.d0, "SELECT name FROM customer WHERE vip = 1")
        repair.repair(sess, champion, alts)
        self.assertEqual(oracle.calls, 0)
        self.assertTrue(all(s.status == "equivalent" for s in sess.steps))

    def test_rejected_behaviour_is_not_judged_twice(self):
        champion = self.norm("SELECT oid FROM orders WHERE qty > 2")
        alts = [self.norm("SELECT oid FROM orders WHERE qty >= 2"),
                self.norm("SELECT oid FROM orders WHERE qty >= 2 AND oid > 0")]
        sess, oracle = session(self.d0, "SELECT oid FROM orders WHERE qty > 2")
        final = repair.repair(sess, champion, alts)
        self.assertEqual(sqlnorm.sql(final), sqlnorm.sql(champion))
        self.assertIn("regression", [s.status for s in sess.steps])

    def test_pair_level_ablation_only_swaps_whole_queries(self):
        champion = self.norm("SELECT name FROM customer WHERE vip = 1")
        alts = [self.norm("SELECT name, city FROM customer WHERE vip = 1"),
                self.norm("SELECT name FROM customer WHERE vip >= 0")]
        sess, _ = session(self.d0, "SELECT name, city FROM customer WHERE vip >= 0", decompose=False)
        final = repair.repair(sess, champion, alts)
        self.assertIn(sqlnorm.sql(final), {sqlnorm.sql(champion)} | {sqlnorm.sql(a) for a in alts})


if __name__ == "__main__":
    unittest.main()

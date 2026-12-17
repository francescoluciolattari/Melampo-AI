"""The lateral branch by analogy of mechanism, by orthologue (17 December 2026): apart from the ranking."""

from melampo.memory import disease_profiles as dp
from melampo.reasoning import ortholog_analogy as oa
from melampo.reasoning.case_diagnosis import diagnose
from test_lateral_intuition import case, lib, m, profile

MP_OBO = """[Term]
id: MP:0000001
name: mammalian phenotype
[Term]
id: MP:0000002
name: abnormal kidney morphology
is_a: MP:0000001
[Term]
id: MP:0000003
name: small kidney
is_a: MP:0000002
[Term]
id: MP:0000009
name: unmapped phenotype
is_a: MP:0000001
"""
SSSOM = ("#curie_map:\n"
         "object_id\tobject_label\tpredicate_id\tconfidence\tsubject_id\tsubject_label\n"
         "HP:K\tkidney sign\tskos:exactMatch\t1\tMP:0000002\tabnormal kidney morphology\n"
         "HP:N\tnarrow\tskos:narrowMatch\t1\tMP:0000009\tunmapped phenotype\n")
# MGI_GenePheno.rpt: composition, allele, allele id, background, MP id, PubMed, marker id(s), genotype id
GENE_PHENO = ("Gene1<tm1>/Gene1<tm1>\tGene1<tm1>\tMGI:1\tB6\tMP:0000003\t123\tMGI:100\tMGI:900\n"
              "Gene1<tm1>/Gene2<tm1>\tx\tMGI:2\tB6\tMP:0000009\t124\tMGI:100,MGI:200\tMGI:901\n")
HMD = "GENE1\t1\tGene1\tMGI:100\tMP:0000001\n"


def build(tmp_path):
    for name, text in (("s.tsv", SSSOM), ("gp.rpt", GENE_PHENO), ("hmd.rpt", HMD)):
        (tmp_path / name).write_text(text)
    return oa.index(sssom=tmp_path / "s.tsv", mp_terms=dp.Terms.from_obo(MP_OBO.splitlines()),
                    gene_pheno=tmp_path / "gp.rpt", hmd=tmp_path / "hmd.rpt",
                    gene_diseases={"GENE1": {"MONDO:12"}})


def test_the_mouse_phenotypes_reach_hpo_through_the_nearest_mapped_term(tmp_path):
    got = build(tmp_path)
    # "small kidney" has no mapping: it takes "abnormal kidney morphology"'s; the genotype of two genes and the
    # narrow match are left out
    assert got["diseases"] == {"MONDO:12": {"genes": {"GENE1"}, "phenotypes": {"HP:K"}}}
    assert got["counts"] == {"mp_mapped": 1, "mouse_genes": 1, "orthologues": 1, "diseases": 1,
                             "annotations": 1, "annotations_mapped_directly": 0}


def test_the_branch_proposes_the_disease_whose_mouse_shows_what_the_first_hypothesis_leaves(tmp_path):
    mice = build(tmp_path)["diseases"]
    known = profile("MONDO:11", "known syndrome", m("h", "hallmark sign", "HP:H", "hallmark"))
    thin = profile("MONDO:12", "new syndrome", m("h", "hallmark sign", "HP:H", "common"))
    library = lib(tmp_path, known, thin)
    facts = [("f1", "hallmark sign", "HP:H"), ("f2", "kidney sign", "HP:K")]
    alone = diagnose(case(*facts), library)
    out = diagnose(case(*facts), library, model_organisms=mice)
    # apart: the ranking is the same
    assert [r["words"] for r in out["ranking"]] == [r["words"] for r in alone["ranking"]]
    assert alone["ortholog_analogy"]["stop"] == "no_model_organism_data"
    branch = out["ortholog_analogy"]
    assert branch["salient"] == ["f2"]
    assert [d["disease"] for d in branch["diseases"]] == ["MONDO:12"]
    d = branch["diseases"][0]
    assert d["explains_salient"] == ["f2"] and d["genes"] == ["GENE1"] and d["status"] == "hypothesis_to_exclude"


def test_upheno_maps_mp_to_hp_directly_and_through_the_species_neutral_term(tmp_path):
    (tmp_path / "u.tsv").write_text(
        "subject_id\tsubject_label\tpredicate_id\tobject_id\n"
        "MP:0000005\ta\tsemapv:crossSpeciesExactMatch\tHP:5\n"
        "UPHENO:1\tb\tsemapv:crossSpeciesExactMatch\tMP:0000006\n"
        "UPHENO:1\tb\tsemapv:crossSpeciesExactMatch\tHP:6\n"
        "UPHENO:2\tc\tsemapv:crossSpeciesExactMatch\tMP:0000007\n")
    (tmp_path / "m.tsv").write_text(SSSOM)
    got = oa.mp_to_hp(tmp_path / "m.tsv", tmp_path / "u.tsv")
    assert got == {"MP:0000002": {"HP:K"}, "MP:0000005": {"HP:5"}, "MP:0000006": {"HP:6"}}


def test_a_mapping_set_without_its_header_line_is_read_with_mgis_columns(tmp_path):
    (tmp_path / "lex.rpt").write_text("#mapping_set_id: x\nHP:7\tA\tskos:exactMatch\t1\tMP:0000008\ta\n")
    assert oa.mp_to_hp(tmp_path / "lex.rpt") == {"MP:0000008": {"HP:7"}}

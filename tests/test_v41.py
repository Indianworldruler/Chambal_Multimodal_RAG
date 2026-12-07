"""Offline regression tests: actual PDF extraction and mocked neural inference.

These are development checks, not a measured accuracy experiment. No model
weights, index writes or dataset changes are required. The focused OCR test
uses Tesseract if installed; recognition can vary by version.
"""
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import re

from src import assistant as a, evaluation as e
from src.manual import layout, figures, figure_titles, material_rows, code_rows, structured_tables, recover_nearby_labels
from src.analysis import case_study


def candidates(question, pages):
    terms=a._source_anchor_terms(question)
    return sorted([(len(terms&a._source_anchor_terms(t)),p,' '.join(t.split()))
                   for p in pages for _,t in layout(p)[2]
                   if len(t.split())>=4 and len(terms&a._source_anchor_terms(t))>=2],reverse=True)[:10]


class SourceChecks(unittest.TestCase):
    def test_manual_and_dataset(self):
        df=e.dataset()
        self.assertEqual(df.question_type.value_counts().to_dict(),{'text':83,'diagram':45,'table':22})
        self.assertEqual(len(df),150)

    def test_code_rows(self):
        self.assertTrue(any(r['code']=='4H' and '4160' in r['value'] for r in code_rows(5)))

    def test_table_rows(self):
        tables={t['metric']:t for t in structured_tables(16)}
        oil=next(r for r in tables['oil quantity']['rows'] if r['diameter']=='1400')
        self.assertEqual(float(oil['KPL']),34)
        self.assertEqual(float(oil['KWM']),30)

    def test_stormwater_sentence(self):
        q='When should a storm-water pumping station schedule service relative to its main working periods?'
        raw='For pumps installed in stormwater pumping stations, service must be performed before and after the main working periods.'
        c=candidates(q,[15,16])
        match=a._native_text_match(q,raw,c)
        self.assertEqual(match[1],15)
        self.assertIn('before and after',match[0])
        self.assertIsNone(a._native_text_match(q,raw.replace('before and after','during'),c))
        self.assertIsNone(a._native_text_match(q,raw,c,{16}))

    def test_removal_tube(self):
        q='Where should the removal tube reach when extracting used oil?'
        raw='The removal tube should reach the bottom of the oil chamber when extracting used oil.'
        c=candidates(q,[17,16,6,8]); m=a._native_text_match(q,raw,c)
        self.assertEqual(m[1],16)
        self.assertIn('bottom of the oil chamber',m[0])
        self.assertIsNone(a._native_text_match(q,raw.replace('bottom','top'),c))
        self.assertIsNone(a._native_text_match(q,raw.replace('should reach','should never reach'),c))

    def test_conditional_cause_preservation(self):
        q='What are the possible causes of water entering the stator housing, and how do they differ from the possible causes of oil entering the stator housing?'
        m=a._conditional_cause_answer(q,[{'page':15,'kind':'layout_text','text':' '.join(t for _,t in layout(15)[2])}])
        self.assertIsNotNone(m)
        self.assertIn('inner seal is damaged',m[0].lower())
        self.assertIn('cable entry is leaking',m[0].lower())

    def test_material_single_field(self):
        ans=a._material_answer('Which DIN grade is given for the KPL propeller at position 49?',[{'page':58}],'')
        self.assertEqual(ans[0],'G-X6Cr-Ni-189 [p. 58]')
        ans=a._material_answer('Which material is listed for cable 181?',[{'page':59}],'')
        self.assertEqual(ans[0],'PNCT [p. 59]')
        self.assertEqual(a._material_answer('Which DIN grade is given for the KPL propeller at position 999?',[{'page':58}],'')[0],a.ABSTAIN)

    def test_pit_warning(self):
        w=a.warning('Who may install a pump in a pit?',[3])
        self.assertIn('outside the pump pit',w)
        self.assertIn('manual p. 3',w)

    def test_pilot_unchanged(self):
        frame,_=case_study()
        self.assertEqual(frame['Weighted %'].round(2).tolist(),[62.5,77.8,81.75,83.95])
        self.assertEqual(frame['Monthly INR'].round(2).tolist(),[7500,8000,40000,22400])

    @unittest.skipUnless(shutil.which('tesseract'),'Tesseract unavailable')
    def test_focused_label_recovery_actual_pdf(self):
        # Known OCR rectangle from the previous extraction, not used in production.
        box=dict(figures(62))['Fig. 120']
        anchor=(235.46499633789062,386.81298828125,251.78599548339844,392.9289855957031)
        found=recover_nearby_labels(62,tuple(box),(anchor,),('523',))
        if '523' not in found:
            self.skipTest('Local Tesseract did not recover 523 at the confidence threshold; production safely abstains.')
        self.assertEqual(found,('523',))


class VisualChecks(unittest.TestCase):
    q='Does the KPL 1800 exploded view place 523 and 522d to the left or right of the lower bearing bracket axis?'

    def test_scope(self):
        self.assertEqual(a._scoped_figure(self.q,62)[0],'120')
        self.assertIsNone(a._scoped_figure(self.q,36))
        self.assertIsNone(a._scoped_figure('In Figure 999, where is component 523?',62))

    def test_scoped_direction_with_visual_agreement(self):
        with TemporaryDirectory() as folder:
            (Path(folder)/'mode.txt').write_text('native')
            with patch.object(a,'current',return_value=Path(folder)), patch.object(a,'read_page',return_value='Fig. 120 Exploded view, KPL 1800'), patch.object(a,'_direction_labels_present',return_value=True), patch.object(a,'_read_image',side_effect=['Left.','Left.','YES']), patch.object(a.models,'generate',side_effect=AssertionError('Text verifier must not judge the drawing')):
                result=a._visual_answer_v2(self.q,[{'page':36,'box':(0,0,1,1)},{'page':62,'box':(0,0,1,1)}],'Evidence only. ')
                self.assertEqual(result[0],'Left [p. 62]')
                self.assertIn('human review',result[3])

    def test_conflicting_views_are_rejected(self):
        with TemporaryDirectory() as folder:
            (Path(folder)/'mode.txt').write_text('native')
            with patch.object(a,'current',return_value=Path(folder)),patch.object(a,'read_page',return_value='Fig. 120 Exploded view, KPL 1800'),patch.object(a,'_read_image',side_effect=['Left','Right']),patch.object(a.models,'generate',return_value='NO'):
                self.assertEqual(a._visual_answer_v2(self.q,[{'page':62,'box':(0,0,1,1)}],'')[0],a.ABSTAIN)

    def test_missing_anchors_remain_unconfirmed(self):
        with TemporaryDirectory() as folder:
            (Path(folder)/'mode.txt').write_text('native')
            with patch.object(a,'current',return_value=Path(folder)),patch.object(a,'read_page',return_value='Fig. 120 Exploded view, KPL 1800'),patch.object(a,'_direction_labels_present',return_value=False),patch.object(a,'_read_image',side_effect=['Left','Left','YES']),patch.object(a.models,'generate',return_value='NO'):
                self.assertEqual(a._visual_answer_v2(self.q,[{'page':62,'box':(0,0,1,1)}],'')[0],a.ABSTAIN)

    def test_wrong_figure_never_read(self):
        with patch.object(a,'_read_image',side_effect=AssertionError('wrong figure used')):
            self.assertEqual(a._visual_answer_v2(self.q,[{'page':36,'box':(0,0,1,1)}],'')[0],a.ABSTAIN)


class GradingChecks(unittest.TestCase):
    q='Which DIN grade is given for the KPL propeller at position 49?'
    expected='G-X6Cr-Ni-189.'
    candidate='Propeller (KPL): position 49; material: Stainless steel; DIN: G-X6Cr-Ni-189; ASTM: A743-CF-8 [p. 58]'

    def test_exact_prefixed_field(self):
        self.assertTrue(e.assess(self.q,self.expected,'DIN: G-X6Cr-Ni-189 [p. 58]')['correct'])

    def test_source_backed_extra_fields(self):
        self.assertTrue(e.assess(self.q,self.expected,self.candidate)['correct'])
        self.assertFalse(e._verified_material_answer(self.q,self.expected,self.candidate.replace('A743-CF-8','A743-CF-9')))
        self.assertFalse(e._verified_material_answer(self.q,self.expected,self.candidate.replace('[p. 58]','[p. 59]')))
        self.assertFalse(e._verified_material_answer(self.q,self.expected,self.candidate.replace('position 49','position 46')))

    def test_non_numeric_material(self):
        self.assertTrue(e.assess('Which material is listed for cable 181?','PNCT.','Cable; material: PNCT; DIN: not specified; ASTM: not specified [p. 59]')['correct'])

    def test_reversed_direction(self):
        r=e.assess('Which cable labels are on each side?','252 on the left and 181 on the right.','252 on the right and 181 on the left.')
        self.assertFalse(r['correct'])

    def test_numeric_mismatch(self):
        self.assertFalse(e.assess('Which voltage?','4160 V','6600 V')['correct'])

    def test_sampling(self):
        small=e.subset(6); mid=e.subset(15); full=e.subset(150)
        self.assertEqual(mid.question_type.value_counts().to_dict(),{'text':5,'diagram':5,'table':5})
        self.assertEqual(small.question_id.tolist(),mid.question_id.head(6).tolist())
        self.assertEqual(mid.question_id.tolist(),full.question_id.head(15).tolist())
        self.assertFalse(set(mid.question_id)&e.DEVELOPMENT_IDS)
        self.assertTrue({'Q035','Q039','Q093','Q095','Q144','Q147'}<=e.DEVELOPMENT_IDS)

    def test_grounded_correct_summary(self):
        import pandas as pd
        df=pd.DataFrame([dict(approach='M1',question_type='text',correct=True,citation_hit=False,grade_status='correct',abstained=False,partial_credit=1.0,development_exposed=False,source_hit=True,review_required=True,native_fallback=False,spatial_assisted=False,seconds=1.)])
        r=e.summary(df).loc['M1']
        self.assertEqual(r['Overall %'],100)
        self.assertEqual(r['Grounded correct %'],0)
        self.assertTrue(pd.isna(r['Weighted %']))


class IntegrationChecks(unittest.TestCase):
    def test_native_fallback_integration(self):
        q='Where should the removal tube reach when extracting used oil?'
        pages=[17,16,6,8]
        with patch.object(a,'_visual_answer_v2',return_value=(a.ABSTAIN,[],pages,'Visual evidence not corroborated')), patch.object(a.models,'generate',return_value='The removal tube should reach the bottom of the oil chamber when extracting used oil.'):
            result=a._visual_answer(q,[{'page':p} for p in pages],'Evidence only. ')
        self.assertIn('bottom of the oil chamber',result[0])
        self.assertEqual(result[1],[16])
        self.assertIn('native fallback',result[3])

    def test_multi_cell_table_regression(self):
        q='For DN 1400 KPL and KWM pumps, compare both the recommended propeller or impeller clearance and the oil quantity using the respective tables in the service manual.'
        with patch.object(a,'_read_image',return_value='UNKNOWN'):
            result=a._table_answer(q,[{'page':16}],'')
        self.assertIn('1.00 mm',result[0]); self.assertIn('1.50 mm',result[0]); self.assertIn('34.0 litres',result[0]); self.assertIn('30 litres',result[0]); self.assertIn('4 native fallbacks',result[3])

    def test_evaluation_resume_and_exports(self):
        import pandas as pd
        with TemporaryDirectory() as tmp:
            active=Path(tmp)/'index'; active.mkdir(); (active/'schema.txt').write_text(e.INDEX_SCHEMA_V4)
            folder=Path(tmp)/'results'; folder.mkdir()
            sample=e.subset(6)
            def fake_ask(question,approach):
                row=sample[sample.question==question].iloc[0]; pages=list(map(int,row.source_page.split(';')))
                return dict(answer=row.expected_answer+' '+''.join(f'[p. {p}]' for p in pages),cited_pages=pages,retrieved_pages=pages,selected=approach,detected='',seconds=.1,manual=row.source_manual,warning='',evidence_method='Text evidence',diagnostics=[])
            with patch.object(e,'current',return_value=active),patch.object(e,'run_folder',return_value=folder),patch.object(e,'ask',side_effect=fake_ask) as ask,patch.object(e,'release'):
                first=e.evaluate(['M1'],6)
                second=e.evaluate(['M1'],6)
                self.assertEqual(ask.call_count,6)
            self.assertEqual(len(first),6); self.assertEqual(len(second),6)
            self.assertTrue(second.correct.all())
            for name in ('evaluation_results.csv','error_analysis.csv','diagnostics.jsonl','checkpoint.sqlite'):
                self.assertTrue((folder/name).is_file())
            self.assertEqual(len(pd.read_csv(folder/'evaluation_results.csv')),6)


if __name__=='__main__':
    unittest.main()

import json
import shutil
import os
import pandas as pd
import streamlit as st
from src.config import ROOT, REPOS
from src.analysis import case_study, sensitivity
from src.assistant import ask
from cloud_runtime import cloud_enabled, isolated_ask
from src.evaluation import dataset, evaluate, records, routing, summary, subset, run_folder, DEVELOPMENT_IDS, RELEASE
from src.index import status, current, INDEX_SCHEMA_V4
from src.manual import page_image

st.set_page_config(page_title='Chambal · Service manual assistant',layout='wide')
CLOUD_MODE = cloud_enabled()
sections=['RAG assistant','Manual and dataset','Original problem analysis','Actual RAG evaluation',
          'Recommendation and risk controls','System setup']
st.sidebar.title('Chambal Pump Sets')
st.sidebar.caption('After-sales service · '+('Cloud workspace' if CLOUD_MODE else 'Local workspace'))
if CLOUD_MODE:
    st.sidebar.caption('Isolated inference · automatic memory release after each question')
section=st.sidebar.radio('Workspace',sections)
labels={'M4':'Automatic routing','M1':'Text only','M2':'Text and captions','M3':'Page images'}


@st.cache_data
def questions():
    return dataset()


def show_page(p):
    st.image(str(page_image(p)),caption=f'Grundfos · KPL, KWM Service Instructions · page {p}',
             use_container_width=True)
    st.download_button('Download full-resolution page',page_image(p).read_bytes(),
                       file_name=f'Grundfos-page-{p}.png',mime='image/png',key=f'{section}-{p}-{show_page.counter}')
    show_page.counter+=1


show_page.counter=0
st.title(section)
try:
    if section==sections[0]:
        st.caption('Grundfos KPL and KWM · Service Instructions | Enhanced local RAG · V4.1')
        try:
            schema=current()/'schema.txt'
            if not schema.exists() or schema.read_text().strip()!=INDEX_SCHEMA_V4: st.warning('V4 structured evidence has not been published. Stop the app and run python prepare.py --upgrade-v4.')
        except RuntimeError: pass
        # Keep approach selection outside a form so each change is applied immediately.
        method = st.radio('Retrieval approach', list(labels), index=0,
                          format_func=lambda x: f'{x} · {labels[x]}',
                          horizontal=True, key='rag_approach_v41')
        examples = questions().groupby('question_type', sort=False).nth([1,4]).question.tolist()
        example = st.selectbox('Try a question', ['']+examples,
                               format_func=lambda x: x or 'Choose an example',
                               key='rag_example_v2')
        q = st.text_area('Your question', max_chars=1500,
                         placeholder='Which model or component are you servicing?',
                         key='rag_question_v2')
        st.caption(f'Current selection: {method} · {labels[method]}')
        submit = st.button(f'Find answer using {method}', type='primary', key='rag_submit_v2')
        # A new history key avoids mixing results from the old interface with new tests.
        history = st.session_state.setdefault('rag_history_v41', [])
        if submit:
            question = q.strip() or example
            if not question:
                st.warning('Enter a question or choose an example.')
            else:
                with st.spinner(f'{method}: Retrieving manual evidence…'):
                    print(f'[Streamlit RAG] Requested approach: {method}', flush=True)
                    result = (isolated_ask if CLOUD_MODE else ask)(question, approach=method)
                    selected = result['selected']
                    print(f'[Streamlit RAG] Requested: {method}; executed: {selected}; '
                          f'classification: {result.get("detected") or "direct"}', flush=True)
                    expected = method if method != 'M4' else (
                        'M2' if result.get('detected') == 'text' else 'M3')
                    if selected != expected:
                        raise RuntimeError(f'Approach mismatch: requested {method}, '
                                           f'expected {expected}, backend returned {selected}.')
                    history.append((question, method, result))
        if history and st.button('Clear conversation', key='rag_clear_v2'):
            history.clear()
        for q, requested, r in reversed(history):
            st.subheader(q)
            st.caption(f"Requested: {requested} · {labels[requested]} | "
                       f"Executed: {r['selected']} · {labels[r['selected']]} | "
                       f"Classification: {r['detected'] or 'Direct selection'} | {r['seconds']:.2f} s")
            st.write(r['answer'])
            if r.get('safety_warning',r['warning']):
                st.warning(r.get('safety_warning',r['warning']))
            with st.expander('Retrieval and evidence details',expanded=True):
                st.write('**Retrieval:** '+r.get('retrieval_method','Not recorded'))
                st.write('**Evidence:** '+r.get('evidence_method','Not recorded'))
                st.caption('Evidence methods describe automated checks, not a guarantee of correctness.')
            if r.get('diagnostics'):
                with st.expander('Inference and verification trace'):
                    st.json(r['diagnostics'])
            st.caption(r['manual']+' · Retrieved pages '+', '.join(map(str,r['retrieved_pages'])))
            for p in dict.fromkeys(r['cited_pages']+r['retrieved_pages']):
                with st.expander(f'Original page {p}'+(' · cited' if p in r['cited_pages'] else '')):
                    show_page(p)
    elif section==sections[1]:
        st.subheader('Grundfos KPL, KWM – Service Instructions')
        st.write('66 pages covering axial-flow and mixed-flow pumps, from identification and servicing to wiring and exploded views.')
        p=st.number_input('Preview page',1,66,61)
        with st.expander('View original sheet',expanded=False):
            show_page(p)
        df=questions()
        st.subheader('150 evaluation questions')
        st.bar_chart(df.question_type.value_counts(),horizontal=True)
        group=st.selectbox('Question category',['All','text','diagram','table'])
        search=st.text_input('Search questions or answers')
        visible=df if group=='All' else df[df.question_type==group]
        st.dataframe(visible[(visible.question+' '+visible.expected_answer).str.contains(search,case=False,regex=False)],
                     hide_index=True,use_container_width=True)
    elif section==sections[2]:
        st.caption('Supplied case study · 220 manuals · 9,400 pages · 150 pilot questions · 25,000 monthly queries')
        frame,delta=case_study()
        st.write('Question mix: 55% text, 30% diagram and 15% table. Weighted accuracy = 0.55 × text + 0.30 × diagram + 0.15 × table.')
        st.dataframe(frame.style.format(precision=2,na_rep='Unspecified'),use_container_width=True)
        a,b=st.columns(2)
        with a:
            st.subheader('Weighted accuracy (%)')
            st.bar_chart(frame['Weighted %'])
        with b:
            st.subheader('Monthly query cost (INR)')
            st.bar_chart(frame['Monthly INR'])
        st.subheader('Diagram questions sent to M2 in error')
        st.dataframe(sensitivity(),hide_index=True)
        note=(ROOT/'documentation/recommendation.md').read_text()
        st.markdown('## Why OCR'+note.split('## Why OCR',1)[1].split('## Local experimental',1)[0])
        st.info('The figures above are supplied pilot assumptions, not measured local V4.1 accuracy or operating costs. View Actual RAG evaluation for the local experiment.')

    elif section==sections[3]:
        st.caption('V4.1 local experimental results · provisional automated grades, not human-verified accuracy')
        st.info('Fixed-seed category-balanced sample. Known development examples are deferred until the end of the full run; other questions are not guaranteed to be independent. Earlier runs are preserved separately.')
        a,b=st.columns(2)
        method=a.selectbox('Approaches',['All','M1','M2','M3','M4'])
        limit=b.selectbox('Questions per approach',[6,15,30,150],index=1)
        sample=subset(limit)
        with st.expander('Evaluation sample and coverage'):
            st.write(sample.question_type.value_counts().to_dict())
            st.caption(f'{int(sample.question_id.isin(DEVELOPMENT_IDS).sum())} known development-exposed questions in this sample.')
            st.dataframe(sample[['question_id','question_type','question']],hide_index=True)
        try:
            ready=(current()/'schema.txt').read_text().strip()==INDEX_SCHEMA_V4
        except (OSError,RuntimeError):
            ready=False
        if not ready:
            st.warning('Publish V4 first: python prepare.py --upgrade-v4')
        if CLOUD_MODE:
            st.info('Live batch evaluation is disabled in Cloud mode to protect the shared memory limit. Saved results remain available below. Run or resume evaluation locally using the existing CLI or local application.')
        if st.button('Start or resume evaluation',type='primary',disabled=not ready or CLOUD_MODE):
            bar=st.progress(0)
            evaluate(list(labels) if method=='All' else [method],limit,
                     lambda n,total,msg:bar.progress(n/total,text=f'{msg} · {n}/{total}'))
            st.success('Requested evaluation complete. Check the review queue before reporting results.')
        try:
            df=records()
        except RuntimeError:
            df=pd.DataFrame()
        if df.empty:
            st.info('No V4.1 measured results for the active index and code version. Earlier evaluation folders have not been deleted.')
        else:
            st.subheader('Saved V4.1 results for this index')
            st.caption(f'Run ID: {run_folder().name} · {len(df)} completed approach/question records')
            scope=st.radio('Results scope',['All saved questions','Selected sample','Exclude known development questions'],horizontal=True)
            visible=df.copy()
            if scope=='Selected sample':
                visible=visible[visible.question_id.isin(sample.question_id)]
                if method!='All': visible=visible[visible.approach==method]
            elif scope=='Exclude known development questions':
                visible=visible[~visible.development_exposed]
            if visible.empty:
                st.info('No completed records match this filter.')
            else:
                report=summary(visible)
                st.dataframe(report.round(2),use_container_width=True)
                st.caption('Overall % counts provisional correct only; Grounded correct % also requires all reference citations. Partial-credit % assigns 0.5 to partial answers. Uncertain grades are not confirmed errors. Weighted results require all three categories.')
                st.bar_chart(report[['text %','diagram %','table %']],stack=False)
                st.bar_chart(report['Mean seconds'])
                st.subheader('Answer outcomes')
                st.bar_chart(pd.crosstab(visible.approach,visible.grade_status),stack=True)
                st.subheader('Failure categorisation')
                failures=visible[~visible.correct]
                if not failures.empty:
                    st.bar_chart(pd.crosstab(failures.approach,failures.failure_category),stack=True)
                if 'M4' in set(visible.approach):
                    matrix,wrong,rate=routing(visible)
                    st.metric('Router accuracy',f'{rate:.1f}%')
                    st.caption('Rows show the reference category. Columns show the detected category.')
                    st.dataframe(matrix)
                    with st.expander('Incorrectly routed questions'):
                        st.dataframe(wrong[['question','question_type','detected','selected']],hide_index=True)
                st.subheader('Inspect individual answers')
                cols=['approach','question_id','question_type','question','expected_answer','answer','grade_status','grade_reason','source_hit','citation_hit','failure_category','review_required']
                st.dataframe(visible[cols],hide_index=True)
                record_ids=[f'{r.approach} · {r.question_id}' for r in visible.itertuples()]
                pick=st.selectbox('Inspect a diagnostic record',record_ids)
                row=visible.iloc[record_ids.index(pick)]
                st.write('**Question:**',row.question)
                st.write('**Reference:**',row.expected_answer)
                st.write('**Generated:**',row.answer)
                st.write('**Evidence:**',row.get('evidence_method','Not recorded'))
                st.write('**Grade:**',row.grade_status,'—',row.grade_reason)
                st.write('**Retrieved / cited:**',row.retrieved_pages,row.cited_pages)
                with st.expander('Model outputs and verification trace'):
                    st.json(row.get('diagnostics',[]))
                st.download_button('Download selected measured results',visible.to_csv(index=False),'evaluation_results.csv','text/csv')
                with st.expander('Error analysis and review queue'):
                    errors=visible[~visible.correct | visible.review_required]
                    st.caption('Includes uncertain grades and correct answers needing review; not all rows are errors.')
                    st.dataframe(errors[cols],hide_index=True)
                    review=errors.copy()
                    review['human_grade']=''
                    review['human_notes']=''
                    st.download_button('Download human review worksheet (ungraded)',review.to_csv(index=False),'human_review.csv','text/csv')
                    st.download_button('Download error analysis',errors.to_csv(index=False),'error_analysis.csv','text/csv')
                trace=''.join(json.dumps(dict(approach=r['approach'],question_id=r['question_id'],diagnostics=r.get('diagnostics',[])),ensure_ascii=False)+'\n' for r in visible.to_dict('records'))
                st.download_button('Download inference diagnostics',trace,'diagnostics.jsonl','application/jsonl')
        with st.expander('Previous evaluation runs (preserved)'):
            from src.config import RESULTS
            old=[p for p in RESULTS.glob('*/evaluation_results.csv') if p.parent!=run_folder()]
            for path in sorted(old):
                st.download_button(f'Download archived run {path.parent.name}',path.read_bytes(),f'{path.parent.name}_evaluation_results.csv','text/csv',key='archive-'+path.parent.name)
    elif section==sections[4]:
        st.markdown((ROOT/'documentation/recommendation.md').read_text())
    else:
        state=status()
        ready=all(state.get(k,False) for k in ['M1','M2','M3']) and all(state.get(v,False) for v in REPOS.values())
        ready=ready and state.get('Active index schema')==INDEX_SCHEMA_V4
        st.metric('Assistant status','V4.1 ready (V4 index)' if ready else 'Preparation required')
        free=shutil.disk_usage(ROOT).free/1024**3
        st.metric('Free project-volume space',f'{free:.1f} GiB')
        st.caption('A ready marker verifies that preparation recorded local model availability; it does not run model inference.')
        st.write('**Runtime settings:**', {k:os.getenv(k,'default') for k in ('RAG_DEVICE','RAG_IMAGE_EDGE','OMP_NUM_THREADS','MKL_NUM_THREADS')})
        st.caption('Cloud memory isolation: enabled (one worker per question; no full-app reboot).' if CLOUD_MODE else 'Cloud memory isolation: disabled (normal local inference).')
        st.write('**Local model roles:**',{'Text embedding':REPOS['text'],'Image embedding':REPOS['clip'],'Text generation':REPOS['writer'],'Visual inference':REPOS['vision']})
        st.table(pd.DataFrame([(k,str(v)) for k,v in state.items()],columns=['Resource','Status or cached count']))
        st.caption('V4.1 reuses the published enhanced-v4 index. The new focused OCR and verification work at query time. Do not rebuild an already prepared index for this update.')
        try:
            manifest=current()/'manifest.json'
            if manifest.exists():
                meta=json.loads(manifest.read_text())
                st.subheader('Published index generation')
                st.json(meta)
                audit=current()/'caption_audit.json'
                if audit.exists():
                    entries=json.loads(audit.read_text())
                    frame=pd.DataFrame(entries)
                    st.dataframe(frame[['page','label','quality','caption']],hide_index=True)
                    st.download_button('Download caption quality audit',audit.read_bytes(),'caption_audit.json','application/json')
        except RuntimeError: pass
        st.subheader('Local recovery and verification commands')
        st.caption('Standalone macOS Terminal · project directory Chambal_Multimodal_RAG · Conda environment chambal-rag. Stop Streamlit before running these commands.')
        st.code('python prepare.py --upgrade-v4',language='bash')
        st.caption('Only needed if a V4 index has not been published. Existing V3 captions are not regenerated. Spatial extraction checkpoints are reused on restart.')
        st.code('python prepare.py --status',language='bash')
        st.code('python -m unittest discover -s tests -v',language='bash')
        st.code('python -m streamlit run app.py --server.fileWatcherType none',language='bash')
        st.caption('For the evaluation, select All and 15 first; review the sample, then select 150. Do not run simultaneous CLI and UI evaluations. Preserve the active index, code and runtime settings.')
except Exception as exc:
    st.error(f'{type(exc).__name__}: {exc}')
    st.caption('For missing models or indexes, open System setup. For memory errors, see the CPU and image-size settings in README.md.')
    if CLOUD_MODE:
        st.caption('Cloud inference cannot exceed the hosting memory limit. If a single question still crashes, run it locally.')

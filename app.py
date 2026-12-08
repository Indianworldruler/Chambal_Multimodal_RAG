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
          'Recommendation and risk controls','System setup','README · Installation and user guide']
st.sidebar.title('Chambal Pump Sets')
st.sidebar.caption('After-sales service · '+('Cloud workspace' if CLOUD_MODE else 'Local workspace'))
if CLOUD_MODE:
    st.sidebar.caption('Isolated inference · automatic memory release after each question')
APPROACH_KEY = 'rag_approach_v41'
EXAMPLE_KEY = 'rag_example_v42'
ACK_KEY = 'rag_cloud_acknowledged_approach'
REPO_URL = 'https://github.com/Indianworldruler/Chambal_Multimodal_RAG'
README_URL = REPO_URL + '#readme'
labels={'M1':'Text only','M2':'Text and captions','M3':'Page images','M4':'Automatic routing'}

# Reset acknowledgement on navigation; a new risky selection needs fresh consent.
def reset_cloud_ack():
    st.session_state[ACK_KEY] = None


def approach_changed():
    reset_cloud_ack()
    st.session_state[EXAMPLE_KEY] = ''


section=st.sidebar.radio('Workspace',sections,on_change=reset_cloud_ack)



# Previously correct, citation-matching demonstrations, not a new test set.
# Ordered by approach: the pinned Streamlit selectbox does not support optgroups.
EXAMPLES = {
    'M1:Q023': ('M1', 'What does the manual require for all control panels regarding protective earthing?'),
    'M1:Q063': ('M1', 'What tool is specified for fitting the KPL 500 shaft seal circlip?'),
    'M2:Q077': ('M2', 'From what viewpoint is normal rotation described as clockwise?'),
    'M2:Q131': ('M2', 'What manufacturer part number is listed for the circlip pliers at position C?'),
    'M3:Q145': ('M3', 'What material is listed for the shaft seal at position 105?'),
    'M3:Q083': ('M3', 'When must the complete start-up procedure be repeated following removal from the pit?'),
    'M4:Q004': ('M4', 'Where can a lifting crew find the pump weight?'),
    'M4:Q090': ('M4', 'Which label points to the small component immediately below propeller 49 on the KPL 500 exploded axis?'),
}


def example_changed():
    picked = st.session_state.get(EXAMPLE_KEY, '')
    if picked in EXAMPLES:
        target = EXAMPLES[picked][0]
        if st.session_state.get(APPROACH_KEY) != target:
            reset_cloud_ack()
            st.session_state[APPROACH_KEY] = target


def requires_cloud_ack(method):
    return (CLOUD_MODE and method in ('M3', 'M4')
            and st.session_state.get(ACK_KEY) != method)


def accept_cloud_risk(method):
    st.session_state[ACK_KEY] = method


def return_to_m1():
    reset_cloud_ack()
    st.session_state[APPROACH_KEY] = 'M1'
    st.session_state[EXAMPLE_KEY] = ''


@st.dialog('⚠️ CAUTION — CLOUD DEPLOYMENT LIMITATION', width='large')
def cloud_warning_dialog(method):
    st.markdown(f'## Do not use {method} on the hosted application')
    st.warning('Run M3 and M4 on your own device for the full multimodal experience.')
    st.markdown(
        '**Why?** M3 uses page-image and vision-language inference. M4 can route '
        'diagram and table questions to M3. These workloads may exceed Streamlit '
        'Community Cloud’s available RAM, causing long waits or application crashes. '
        'This has occurred during hosted testing. Automatic worker-memory release '
        'is already enabled, but cannot remove the peak memory demand of a single query. '
        'M4 text questions may work; visual routes are more demanding.'
    )
    st.markdown(f'### Recommended: [Clone or download the GitHub repository]({REPO_URL})')
    st.markdown(f'Follow the [README installation and troubleshooting guide]({README_URL}) '
                'or open **README · Installation and user guide** in the workspace sidebar.')
    st.caption('Continue only if you accept the risk of slow responses or a hosted crash. '
               'Closing this dialog without continuing will not enable inference.')
    a, b = st.columns(2)
    if a.button('Use M1 instead', key='cloud_warning_back', on_click=return_to_m1,
                use_container_width=True):
        st.rerun()
    if b.button('OK — Continue at my own risk', key='cloud_warning_continue',
                type='primary', on_click=accept_cloud_risk, args=(method,),
                use_container_width=True):
        st.rerun()


def recommendation_text():
    # Keep the original recommendation file and its industrial-pilot calculations intact.
    # Replace the outdated experimental plan only in the displayed recommendation.
    text = (ROOT/'documentation/recommendation.md').read_text(encoding='utf-8')
    old = ('Use a fixed, documented code version and published index. First run 15 questions '
           'per approach (five from each category). Then evaluate all 150 questions on all '
           'four approaches (600 records). The fixed-seed nested sample defers known '
           'development-exposed IDs, including the V4 preliminary sample, but is not a '
           'guaranteed independent holdout. Report full-set and known-development-excluded '
           'results separately. Do not tune using final evaluation answers and then claim '
           'held-out accuracy.')
    new = ('The completed V4.1 local experiment uses **30 questions per approach (120 records)** '
           'from the 150-question dataset: ten text, ten diagram and ten table questions per '
           'approach. The fixed-seed nested sample defers known development-exposed IDs but '
           'is not a guaranteed independent holdout. Use **All → 30 → Selected sample** in '
           'Actual RAG evaluation to isolate the comparable records; earlier partial runs '
           'can contain extra M4 records. A new 600-record evaluation is not required for '
           'the completed experiment. Do not claim full-dataset or held-out accuracy.\n\n'
           'The completed sample had provisional automatically graded accuracy of **M1: 30%, '
           'M2: 33.33%, M3: 6.67%, M4: 20%**, with M4 routing accuracy of **73.33%**. '
           'These are measured local sample results, not independently human-verified scores. '
           'M2 led this sample; the industrial pilot recommendation for M4 is a separate '
           'candidate architecture, not a demonstrated local winner.')
    text = text.replace(old, new)
    text = text.replace('Select the final recommendation only after the measured results and human review.',
                        'Retain the supplied pilot architecture as a candidate; use the measured '
                        'sample and source review to qualify the final recommendation.')
    return text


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
        method = st.radio('Retrieval approach', list(labels), index=0 if CLOUD_MODE else 3,
                          format_func=lambda x: f'{x} · {labels[x]}',
                          horizontal=True, key=APPROACH_KEY, on_change=approach_changed)
        picked = st.selectbox('Try a question', ['']+list(EXAMPLES),
                              format_func=lambda x: (f'{EXAMPLES[x][0]} · {EXAMPLES[x][1]}'
                                                     if x else 'Choose an example'),
                              key=EXAMPLE_KEY, on_change=example_changed)
        example = EXAMPLES[picked][1] if picked in EXAMPLES and EXAMPLES[picked][0] == method else ''
        st.caption('Two previously successful examples per approach, ordered M1–M4. '
                   'Choosing an example selects its approach automatically. A typed question '
                   'takes priority. Results can vary; examples do not establish accuracy.')
        if CLOUD_MODE:
            st.warning('Hosted demonstration: prefer M1 and M2. M3 and M4 are recommended '
                       'for local execution only because visual inference may exceed Cloud memory.')
            st.markdown(f'[GitHub repository]({REPO_URL}) · [README and local setup]({README_URL})')
        blocked = requires_cloud_ack(method)
        if blocked:
            st.info('Acknowledge the Cloud caution before running this approach. '
                    'If you closed the popup, use the button below to reopen it.')
            st.button('Open Cloud caution', key='reopen_cloud_warning')
            cloud_warning_dialog(method)
        q = st.text_area('Your question', max_chars=1500,
                         placeholder='Which model or component are you servicing?',
                         key='rag_question_v2')
        st.caption(f'Current selection: {method} · {labels[method]}')
        submit = st.button(f'Find answer using {method}', type='primary', key='rag_submit_v2',
                           disabled=blocked)
        # A new history key avoids mixing results from the old interface with new tests.
        history = st.session_state.setdefault('rag_history_v41', [])
        if submit and not requires_cloud_ack(method):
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
        st.info('Completed experiment: 30 questions per approach (120 records, ten of each category per approach). The full dataset contains 150 questions. Use All → 30 → Selected sample for the comparable results; earlier partial runs are preserved. The fixed-seed sample defers known development examples but is not a guaranteed independent holdout.')
        a,b=st.columns(2)
        method=a.selectbox('Approaches',['All','M1','M2','M3','M4'])
        limit=b.selectbox('Questions per approach',[6,15,30,150],index=2)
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
            scope=st.radio('Results scope',['All saved questions','Selected sample','Exclude known development questions'],index=1,horizontal=True)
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
        st.markdown(recommendation_text())
        st.markdown('### Hosted deployment limitation')
        st.warning('Use M3 and M4 locally. Streamlit Community Cloud may not have sufficient RAM for visual inference, even with automatic per-question worker memory release. M1 and M2 are preferred for hosted demonstrations.')
        st.markdown(f'[Local installation guide]({README_URL})')
    elif section==sections[5]:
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
        st.code('python prepare.py --status',language='bash')
        st.caption('Check status first. If models and indexes are ready, skip preparation. If Git LFS resources are missing, recover them from the repository before rebuilding anything.')
        st.code('git lfs pull',language='bash')
        st.caption('Only when repository LFS resources are missing or incomplete. See the README for fresh installation and recovery if resources cannot be restored.')
        st.code('python prepare.py --upgrade-v4',language='bash')
        st.caption('Only needed for an existing complete V3 preparation without a published V4 index. Existing V3 captions are not regenerated. Spatial extraction checkpoints are reused on restart.')
        st.code('python -m unittest discover -s tests -v',language='bash')
        st.code('python -m streamlit run app.py --server.fileWatcherType none',language='bash')
        st.caption('The completed V4.1 experiment is All → 30 → Selected sample (120 records). Do not repeat the evaluation unless required. Do not run simultaneous CLI and UI evaluations. Preserve the active index, code and runtime settings.')
        st.info('Cloud mode uses isolated workers, not unlimited RAM. Prefer local execution for M3/M4 and all batch evaluations.')
        st.markdown(f'[GitHub repository]({REPO_URL}) · [README and troubleshooting]({README_URL})')
    elif section==sections[6]:
        st.caption('Installation, local and hosted usage, recovery commands and troubleshooting — loaded directly from README.md in the project root.')
        st.markdown(f'[View README on GitHub]({README_URL})')
        readme = ROOT/'README.md'
        if readme.is_file():
            content = readme.read_text(encoding='utf-8')
            st.download_button('Download README.md',content,file_name='README.md',mime='text/markdown')
            st.info('The workspace now includes this seventh guide section and grouped, previously successful demonstration questions. The original README examples remain useful for manual testing.')
            st.markdown(content,unsafe_allow_html=False)
        else:
            st.warning('README.md is missing from the project root. Restore it beside app.py or open the GitHub guide above.')
except Exception as exc:
    st.error(f'{type(exc).__name__}: {exc}')
    st.caption('For missing models or indexes, open System setup. For memory errors, see the CPU and image-size settings in README.md.')
    if CLOUD_MODE:
        st.caption('Cloud inference cannot exceed the hosting memory limit. If a single question still crashes, run it locally.')

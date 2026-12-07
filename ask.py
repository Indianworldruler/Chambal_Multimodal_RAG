import argparse
from src.assistant import ask

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('approach',choices=['M1','M2','M3','M4'])
    parser.add_argument('question')
    args=parser.parse_args()
    try:
        result=ask(args.question,args.approach)
        print(result['answer'],result['warning'],sep='\n')
        print('Retrieved pages:',result['retrieved_pages'],'Approach:',result['selected'])
    except (ValueError,RuntimeError,OSError) as exc:
        parser.exit(1,str(exc)+'\n')

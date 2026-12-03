"""Evidence-backed document labels; no directional trading labels."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
LABELS = {
    '1225320818': dict(document_type='remuneration_policy', event_stage='policy_adopted',
        evidence='公司因财务造假等错报对财务报告进行追溯重述时',
        interpretation='Conditional policy clause, not evidence of actual accounting misconduct.'),
    '1225320817': dict(document_type='subsidiary_guarantee', event_stage='contract_signed',
        evidence='担保的最高债权本金为人民币4,000万元',
        interpretation='Subsidiary guarantee contract; not automatically negative news. Announcement says no overdue guarantees.'),
    '1225320816': dict(document_type='meeting_legal_opinion', event_stage='meeting_procedure_review',
        evidence='并不对本次股东会所审议的议案内容',
        interpretation='Procedural legal opinion; not independent verification of the economics of each proposal.'),
    '1225320815': dict(document_type='shareholder_resolutions', event_stage='shareholder_approval',
        evidence='关于公司2026年度向特定对象发行A股股票方案的议案',
        interpretation='Multiple resolutions including financing approval; not completed issuance. Event-level decomposition still required.'),
}

def main():
    originals = json.loads((OUT/'notice_candidates.json').read_text(encoding='utf-8'))
    reviewed = []
    for row in originals:
        label = LABELS[row['announcement_id']]
        text = ''.join((OUT/'notices'/f"{row['announcement_id']}.txt").read_text(encoding='utf-8').split())
        assert ''.join(label['evidence'].split()) in text
        reviewed.append(dict(**row, document_review=label, directional_label=None,
                             first_version_verified=False, event_feature_ready=False))
    (OUT/'document_reviews.json').write_text(json.dumps(reviewed, ensure_ascii=False, indent=2), encoding='utf-8')
    print('4 document classifications checked against original text; no predictive labels assigned.')

if __name__ == '__main__':
    main()

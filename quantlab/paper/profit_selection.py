"""Choose a candidate only from completed, cost-stressed validation accounts."""
def choose_candidate(records):
    eligible={name:rows for name,rows in records.items()
        if all(row['net_return']>0 and abs(row['drawdown'])<=.15 and row['pause_fraction']<=.1 for row in rows)}
    if not eligible:
        return 'cash'
    return min(eligible,key=lambda name:(-min(row['net_return'] for row in eligible[name]),name))

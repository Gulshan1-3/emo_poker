import json
import os
import urllib.request
from emo_poker.utils import load_env

def fetch_all_hands(limit=300):
    load_env()
    key = os.environ.get('OPENPOKER_API_KEY')
    if not key:
        return []
    url = f'https://api.openpoker.ai/api/me/hand-history?limit={limit}'
    req = urllib.request.Request(
        url,
        headers={'Authorization': f'Bearer {key}', 'User-Agent': 'EmoPoker-Bot/1.0'}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        return data if isinstance(data, list) else data.get('hands', [])
    except Exception as e:
        print(f'Error: {e}')
        return []

def main():
    hands = fetch_all_hands()
    total = len(hands)
    if not total:
        print('No hands found.')
        return

    net_chips = sum(h.get('profit', 0) for h in hands)
    wins = [h for h in hands if h.get('profit', 0) > 0]
    losses = [h for h in hands if h.get('profit', 0) < 0]
    breakeven = [h for h in hands if h.get('profit', 0) == 0]

    vpip = sum(1 for h in hands if any(a.get('action') in ('call', 'raise') for a in h.get('actions', []) if a.get('street') == 'preflop'))
    pfr = sum(1 for h in hands if any(a.get('action') == 'raise' for a in h.get('actions', []) if a.get('street') == 'preflop'))
    preflop_folds = sum(1 for h in hands if any(a.get('action') == 'fold' for a in h.get('actions', []) if a.get('street') == 'preflop'))
    postflop_folds = sum(1 for h in hands if any(a.get('action') == 'fold' for a in h.get('actions', []) if a.get('street') != 'preflop'))

    bets_raises = sum(1 for h in hands for a in h.get('actions', []) if a.get('action') in ('raise', 'bet'))
    calls = sum(1 for h in hands for a in h.get('actions', []) if a.get('action') == 'call')

    saw_flop = [h for h in hands if len(h.get('board', [])) >= 3]
    saw_flop_wins = [h for h in saw_flop if h.get('profit', 0) > 0]
    saw_river = [h for h in hands if len(h.get('board', [])) == 5]
    showdowns = [h for h in saw_river if any(a.get('street') in ('river', 'showdown') for a in h.get('actions', []))]
    showdown_wins = [h for h in showdowns if h.get('profit', 0) > 0]

    print('=' * 80)
    print(f'OPENPOKER STATISTICAL REPORT: {total} HANDS')
    print('=' * 80)
    print(f'• Total Hands Played:        {total}')
    print(f'• Cumulative Net Profit:     {net_chips:+d} chips')
    print(f'• Overall Win Rate:          {(net_chips / 20.0) / (total / 100.0):+.2f} bb/100')
    print(f'• Hand Win Rate:             {len(wins)}/{total} ({len(wins)/total*100:.1f}%)')
    print(f'• Hands Lost:                {len(losses)}/{total} ({len(losses)/total*100:.1f}%)')
    print(f'• Hands Folded Preflop (0):  {len(breakeven)}/{total} ({len(breakeven)/total*100:.1f}%)')
    print(f'• VPIP:                      {vpip/total*100:.1f}%')
    print(f'• PFR:                       {pfr/total*100:.1f}%')
    print(f'• Aggression Factor (AF):    {bets_raises/max(1, calls):.2f}')
    print(f'• Preflop Folds:             {preflop_folds} ({preflop_folds/total*100:.1f}%)')
    print(f'• Postflop Folds:            {postflop_folds} ({postflop_folds/total*100:.1f}%)')
    print(f'• Won When Saw Flop (WWSF):  {len(saw_flop_wins)}/{len(saw_flop)} ({len(saw_flop_wins)/max(1, len(saw_flop))*100:.1f}%)')
    print(f'• Won at Showdown (W):    {len(showdown_wins)}/{len(showdowns)} ({len(showdown_wins)/max(1, len(showdowns))*100:.1f}%)')
    print('=' * 80)
    print('\n--- TOP 6 BIGGEST WINS ---')
    by_profit_desc = sorted(hands, key=lambda x: x.get('profit', 0), reverse=True)
    for h in by_profit_desc[:6]:
        print(f"Hand #{h.get('hand_number')}: {h.get('profit'):+d} chips | Hole: {h.get('hole_cards')} | Board: {h.get('board')} | Pot: {h.get('pot_total')}")

    print('\n--- TOP 6 BIGGEST LOSSES ---')
    by_profit_asc = sorted(hands, key=lambda x: x.get('profit', 0))
    for h in by_profit_asc[:6]:
        print(f"Hand #{h.get('hand_number')}: {h.get('profit'):+d} chips | Hole: {h.get('hole_cards')} | Board: {h.get('board')} | Pot: {h.get('pot_total')}")

if __name__ == '__main__':
    main()

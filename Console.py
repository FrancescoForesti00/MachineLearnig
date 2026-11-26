import AdaptiveHedge
import FixedHedge

print('Welcome!!!\nSelect which algorithm you want to use:\nhedge\nadaptive_hedge\n')

flag = True

while flag:
    choice = input()
    if choice == 'hedge':
        FixedHedge.algo()
        flag = False
    elif choice == 'adaptive_hedge':
        AdaptiveHedge.algo()
        flag = False
    else:
        print('Select on of the available algorithms\n')






"""RegPix3D pipeline helpers from evaluate v2 odise adapter."""

def centered(bank):
    return bank - bank.mean(0)

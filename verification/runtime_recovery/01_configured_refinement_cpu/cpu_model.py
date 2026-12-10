def load(settings):
    def infer(request):
        raise ValueError("deliberate CPU daemon failure")
    return infer

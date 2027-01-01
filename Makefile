.PHONY: test verify
test verify:
	bash scripts/verify.sh

.PHONY: test-native
test-native:
	bash scripts/verify_native.sh

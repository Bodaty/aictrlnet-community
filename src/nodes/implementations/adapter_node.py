"""Adapter node for calling external adapters."""

import asyncio
import logging
import re
from typing import Any, Dict

from nodes.base_node import AdapterCallError, BaseNode
from core.error_refs import log_failure


logger = logging.getLogger(__name__)

# Upstream errors that are usually gone on a second try: rate limits and server-side
# failures. A 4xx other than 429 (bad key, bad request) is never retried.
SEALED = "$sealed"
_PLACEHOLDER_RE = re.compile(r"\[\[([a-z_]{1,32})\]\]")
# A filled URL goes into email text and HTML attributes as it is: https, and no character that could leave
# an attribute or start markup.
_SAFE_URL_RE = re.compile(r"https://[A-Za-z0-9._~:/?=%+-]{1,1000}")


SEAL_PURPOSE = "adapter-node-seal"


def _run_binding(context: Dict[str, Any]) -> bytes:
    tenant, run = (context or {}).get("tenant_id"), (context or {}).get("workflow_instance_id")
    if not tenant or not run:
        raise ValueError("sealed values need the run's tenant and execution")
    return f"{tenant}\x1f{run}".encode()


def seal(value: Any, context: Dict[str, Any]) -> Dict[str, str]:
    """``value`` sealed for this run, as ``{"$sealed": ...}``: what the run keeps. Its own key (core.crypto
    ``seal_for``, purpose ``adapter-node-seal``), bound to the run's tenant and execution, so only a later step of
    the same run opens it: never a credential's ciphertext, a literal in the definition, or another run's links."""
    from core.crypto import seal_for

    return {SEALED: seal_for(SEAL_PURPOSE, value, _run_binding(context))}


def unseal(value: Any, context: Dict[str, Any]) -> Any:
    """The value inside a ``seal`` made in this run; ValueError for anything else."""
    from core.crypto import open_sealed

    if not isinstance(value, dict) or set(value) != {SEALED} or not isinstance(value[SEALED], str):
        raise ValueError("fill_sealed: the source is not a sealed value")
    try:
        return open_sealed(SEAL_PURPOSE, value[SEALED], _run_binding(context))
    except ValueError:
        raise ValueError("fill_sealed: the sealed value was not sealed in this run") from None


DEFAULT_RETRY_ERROR_CODES = ("HTTP_429", "HTTP_500", "HTTP_502", "HTTP_503", "HTTP_504", "HTTP_520", "HTTP_529")


class AdapterNode(BaseNode):
    """Node that calls an adapter.

    ``output_key``: when set, the step's whole output (the adapter's answer, a dry run, or a
    failure kept by ``fail_on_error: false`` with its ``_failed``, ``error`` and ``error_code``)
    is returned under that one key. The run's data accumulates step over step, so a later step
    can tell this call's answer from another adapter step's, including whether it failed.

    ``seal_output_keys``: keys of the adapter's answer kept sealed for this run (``seal``), so a working link the adapter
    returns (the lead store's unsubscribe, delete and confirm links) never lands in the run's stored data.
    ``fill_sealed: {"from": path, "into": [param, ...]}`` decrypts that sealed map only while this call is made
    and puts each https URL in place of its ``[[name]]`` placeholder in those parameters; a placeholder left
    unfilled, or a value that isn't a safe https URL, refuses the call. Outputs and dry runs keep placeholders.

    ``degrade_on_error``: a reason (such as ``"send_failed"``). When the call fails and the
    failure is kept (``fail_on_error: false``), the step's output also carries a top-level
    ``degraded`` marker ``{reason, detail: {adapter, capability, error_code}}``, beside any
    ``output_key``, so the run ends ``completed`` with the failure on its ``output_data.degraded``
    instead of hiding it.
    """

    async def execute(
        self,
        input_data: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute adapter call."""
        params = self.config.parameters or {}
        output = await self._call(input_data, context)
        output_key = params.get("output_key")
        result = output
        if isinstance(output_key, str) and output_key.strip():
            result = {output_key.strip(): output}
        reason = params.get("degrade_on_error")
        if isinstance(reason, str) and reason.strip() and isinstance(output, dict) and output.get("_failed"):
            result = {**result, "degraded": {"reason": reason.strip(), "detail": {
                "adapter": output.get("_adapter_called"),
                "capability": output.get("_capability_used"),
                "error_code": output.get("error_code"),
            }}}
        return result

    async def _call(
        self,
        input_data: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        # Get adapter configuration
        adapter_id = self.config.adapter_id or self.config.parameters.get("adapter_id")
        capability = self.config.adapter_capability or self.config.parameters.get("capability")

        # Dynamic per-item adapter routing: when `adapter_id_from` names an input
        # path (dot notation), resolve the adapter from the current input data.
        # This lets a loop fan a query out across engines (GEO multi-engine):
        # each iteration's item carries its engine, picked up here.
        adapter_id_from = self.config.parameters.get("adapter_id_from")
        if adapter_id_from:
            resolved = self._get_nested_value(input_data, adapter_id_from)
            if resolved:
                adapter_id = resolved

        if not adapter_id:
            raise ValueError("No adapter_id specified")
        if not capability:
            raise ValueError("No capability specified")
        
        logger.info(f"Calling adapter {adapter_id} with capability {capability}")

        # Prepare adapter parameters
        adapter_params = self._prepare_adapter_params(input_data, context)

        # Dry-run: simulate without touching the external system. Honors the workflow-level
        # is_dry_run (the runtime threads it into every node) and a node-level is_dry_run/
        # dry_run. The starters run this way until a real integration is connected.
        node_dry_run = self.config.parameters.get("is_dry_run")
        if node_dry_run is None:
            node_dry_run = self.config.parameters.get("dry_run", False)
        if (context or {}).get("is_dry_run") or node_dry_run:
            logger.info(
                "Adapter node %s dry-run: would call %s/%s", self.config.id, adapter_id, capability
            )
            return {
                "_dry_run": True,
                "_adapter_called": adapter_id,
                "_capability_used": capability,
                "would_send": adapter_params,
            }

        try:
            call_params = self._fill_sealed(adapter_params, input_data, context)
            if self.config.parameters.get("seal_output_keys"):
                _run_binding(context)  # refuse before the call, not after the answer is in
            # Call adapter, retrying a transient failure when the step asks for it.
            result, attempts = await self._call_with_retry(adapter_id, capability, call_params, context)

            # Process adapter response
            output = self._seal_output(self._process_adapter_response(result), context)

            # Add metadata
            output["_adapter_called"] = adapter_id
            output["_capability_used"] = capability
            if attempts > 1:
                output["_attempts"] = attempts

            return output

        except Exception as e:
            # "Real when connected, else dry-run": when an opt-in node points at an OAuth
            # integration the user hasn't connected, simulate instead of failing so the
            # workflow still completes (the curriculum hands-on before the user connects).
            from nodes.template_utils import CredentialsUnavailable
            if (
                isinstance(e, CredentialsUnavailable)
                and not getattr(e, "connected", False)
                and self.config.parameters.get("dry_run_if_unconnected")
            ):
                # gmail-primary, user-email fallback. When the opt-in primary adapter
                # (e.g. a user's Gmail OAuth) isn't connected, prefer a fallback adapter
                # (e.g. the SendGrid `email` adapter) the running user (or workflow owner)
                # configured THEMSELVES — so Bodaty, whose own SendGrid row exists, actually
                # sends, while everyone else still simulates safely (the cohort room-of-20).
                # Deliberately NOT the tenant-scoped getter: on multi-tenant SaaS all
                # self-serve signups share DEFAULT_TENANT, so its shared-row fall-through
                # would let one stored email credential send on behalf of every tenant.
                # The send below reuses these exact credentials — the row that justifies
                # the fallback is the row that sends.
                fallback_adapter_id = self.config.parameters.get("fallback_adapter_id")
                if fallback_adapter_id:
                    from nodes.template_utils import (
                        get_adapter_credentials_for_user,
                        resolve_send_fallback_user,
                    )
                    effective_user = resolve_send_fallback_user(context)
                    try:
                        fallback_creds = await get_adapter_credentials_for_user(
                            fallback_adapter_id, effective_user
                        )
                    except Exception:  # pragma: no cover - cred lookup must not crash the node
                        fallback_creds = None
                    if fallback_creds:
                        logger.info(
                            "Adapter node %s: %s not connected -> falling back to %s",
                            self.config.id, adapter_id, fallback_adapter_id,
                        )
                        try:
                            result = await self.call_adapter(
                                adapter_id=fallback_adapter_id,
                                capability=capability,
                                parameters=adapter_params,
                                context=context,
                                credentials=fallback_creds,
                            )
                        except Exception as fb_err:
                            # The fallback genuinely failed to send (e.g. SMTP error).
                            # Respect fail_on_error like the primary path — never crash a
                            # governed run silently; surface it or record it in the audit.
                            log_failure(
                                logger, f"Adapter node {self.config.id} fallback {fallback_adapter_id}", fb_err
                            )
                            if self.config.parameters.get("fail_on_error", True):
                                raise
                            return {
                                "error": str(fb_err),
                                "_adapter_called": fallback_adapter_id,
                                "_capability_used": capability,
                                "_fallback_adapter": fallback_adapter_id,
                                "_failed": True,
                            }
                        output = self._process_adapter_response(result)
                        output["_adapter_called"] = fallback_adapter_id
                        output["_capability_used"] = capability
                        output["_fallback_adapter"] = fallback_adapter_id
                        return output

                # No usable fallback -> simulate (the existing safe behaviour).
                logger.info(
                    "Adapter node %s: %s not connected -> dry-run fallback",
                    self.config.id, adapter_id,
                )
                return {
                    "_dry_run": True,
                    "_not_connected": True,
                    "_adapter_called": adapter_id,
                    "_capability_used": capability,
                    "would_send": adapter_params,
                }

            log_failure(logger, "Adapter call", e)
            # Check if we should fail or continue
            if self.config.parameters.get("fail_on_error", True):
                raise
            else:
                return {
                    "error": str(e),
                    "error_code": getattr(e, "error_code", None),
                    "_adapter_called": adapter_id,
                    "_capability_used": capability,
                    "_failed": True
                }
    
    def _seal_output(self, output: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        keys = self.config.parameters.get("seal_output_keys") or []
        if not keys:
            return output
        output = dict(output)
        for key in keys:
            if key in output and output[key] is not None:
                output[key] = seal(output[key], context)
        return output

    def _fill_sealed(self, adapter_params: Dict[str, Any], input_data: Dict[str, Any],
                     context: Dict[str, Any]) -> Dict[str, Any]:
        spec = self.config.parameters.get("fill_sealed")
        if not spec:
            return adapter_params
        values = unseal(self._get_nested_value(input_data, str(spec.get("from") or "")), context)
        if not isinstance(values, dict):
            raise ValueError("fill_sealed: the sealed value is not a map")
        filled = dict(adapter_params)
        for param in spec.get("into") or []:
            text = filled.get(param)
            if not isinstance(text, str):
                continue

            def put(match):
                url = values.get(match.group(1))
                if not isinstance(url, str) or not _SAFE_URL_RE.fullmatch(url):
                    raise ValueError(f"fill_sealed: no safe https value for [[{match.group(1)}]]")
                return url

            filled[param] = _PLACEHOLDER_RE.sub(put, text)
        return filled

    async def _call_with_retry(self, adapter_id, capability, adapter_params, context):
        """Call the adapter; on an error whose code is in ``retry_on_error_codes``,
        wait and try again, up to ``retry_attempts`` more times (default 0: no retry).
        The wait starts at ``retry_backoff_seconds`` and doubles each time. Any other
        error, or the last attempt's error, is raised as before."""
        params = self.config.parameters or {}
        try:
            retries = max(0, int(params.get("retry_attempts", 0) or 0))
        except (TypeError, ValueError):
            retries = 0
        try:
            delay = max(0.0, float(params.get("retry_backoff_seconds", 2) or 0))
        except (TypeError, ValueError):
            delay = 2.0
        codes = set(params.get("retry_on_error_codes") or DEFAULT_RETRY_ERROR_CODES)
        attempt = 0
        while True:
            attempt += 1
            try:
                result = await self.call_adapter(
                    adapter_id=adapter_id,
                    capability=capability,
                    parameters=adapter_params,
                    context=context,
                )
                return result, attempt
            except AdapterCallError as e:
                if attempt > retries or e.error_code not in codes:
                    raise
                log_failure(
                    logger,
                    f"Adapter node {self.config.id}: {adapter_id}/{capability} (error code {e.error_code}, "
                    f"attempt {attempt} of {retries + 1}, retrying in {delay:.0f}s)",
                    e, logging.WARNING,
                )
                await asyncio.sleep(delay)
                delay *= 2

    def _prepare_adapter_params(
        self,
        input_data: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare parameters for the adapter call.

        Three sources, combined so adapter nodes are as expressive as notification nodes:
        - ``params``: literal/static values, with ``{{dotted.path}}`` templates resolved
          against the accumulated workflow data (e.g. a composed calendar summary, or a
          fixed QuickBooks expense account_id). The base layer.
        - ``parameter_mapping``: ``{adapter_param: dotted.path}`` pulled dynamically from
          input_data. Overlays the static base (mapping wins on conflict).
        - if neither is set, the raw input_data is passed through (unchanged legacy behaviour).
        """
        static_params = self.config.parameters.get("params") or {}
        param_mapping = self.config.parameters.get("parameter_mapping", {})

        if not static_params and not param_mapping:
            # Use input data directly (unchanged legacy behaviour).
            return input_data

        adapter_params: Dict[str, Any] = {}
        if static_params:
            from nodes.template_utils import resolve_templates
            tmpl_ctx = {"input_data": input_data, **input_data}
            adapter_params = resolve_templates(dict(static_params), tmpl_ctx)

        for adapter_param, source_path in param_mapping.items():
            # Support simple dot notation for nested access
            value = self._get_nested_value(input_data, source_path)
            if value is not None:
                adapter_params[adapter_param] = value

        return adapter_params
    
    def _get_nested_value(self, data: Dict[str, Any], path: str) -> Any:
        """Get value from nested dictionary using dot notation."""
        parts = path.split(".")
        current = data
        
        for part in parts:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        
        return current
    
    def _process_adapter_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """Process adapter response."""
        # Get response mapping
        response_mapping = self.config.parameters.get("response_mapping", {})
        
        if response_mapping:
            # Map adapter response to output
            output = {}
            
            for output_key, response_path in response_mapping.items():
                value = self._get_nested_value(response, response_path)
                if value is not None:
                    output[output_key] = value
            
            return output
        else:
            # Return response as-is
            return response